//! Format plugins through real libraries: the test plugin (crate adam-format-testplugin, built
//! here) loaded from `GEAR_COMP_PLUGINS`, its clips opened and read as the engine reads any clip, a
//! file it refuses left to the other readers, and a library of another interface version
//! skipped with its reason. No graphics card is used.
//!
//! The numbers are the test plugin's (see its `lib.rs`).

use adam_engine::format_plugins;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

/// The test plugin's library, built in a target folder of its own (the outer build's is locked).
fn build(tag: &str, features: &[&str]) -> PathBuf {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("adam-format-testplugin").join("Cargo.toml");
    let target = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("format-testplugin-{tag}"));
    let mut cmd = Command::new(env!("CARGO"));
    cmd.args(["build", "--quiet", "--manifest-path"]).arg(&manifest).arg("--target-dir").arg(&target);
    if !features.is_empty() {
        cmd.arg("--features").arg(features.join(","));
    }
    assert!(cmd.status().expect("cargo runs").success(), "the test plugin builds");
    let lib = target.join("debug").join(adam_core::platform::library_file_name("adam_format_testplugin"));
    assert!(lib.is_file(), "{} built", lib.display());
    lib
}

struct Setup {
    /// The library of another interface version.
    other: PathBuf,
    /// A folder of clips: `chart.tchart`, `chart.tchartrgb`, `torn.tchartbad`, `stray.tchartno`,
    /// `chart.mov` (the plugin's) and `film.mov` (not the plugin's).
    dir: PathBuf,
}

/// Builds the libraries and names them in `GEAR_COMP_PLUGINS` before the engine first looks for
/// plugins (they are loaded once per process).
fn setup() -> &'static Setup {
    static S: OnceLock<Setup> = OnceLock::new();
    S.get_or_init(|| {
        let good = build("good", &[]);
        let other = build("other", &["other-interface"]);
        std::env::set_var(format_plugins::ENV, std::env::join_paths([&good, &other]).unwrap());
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("format-plugin-clips-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for name in ["chart.tchart", "chart.tchartrgb", "torn.tchartbad", "stray.tchartno"] {
            std::fs::write(dir.join(name), b"x").unwrap();
        }
        std::fs::write(dir.join("chart.mov"), b"ADAM-TEST-CHART and the rest").unwrap();
        std::fs::write(dir.join("film.mov"), b"not a film either, but not the plugin's").unwrap();
        Setup { other, dir }
    })
}

fn clip(name: &str) -> String {
    setup().dir.join(name).to_string_lossy().replace('\\', "/")
}

/// What the mosaic clip's every pixel is at frame `frame` (1..), in ACEScg.
fn mosaic_colour(frame: i32) -> [f32; 3] {
    let m = format_plugins::to_acescg("lin_rec709_scene").unwrap();
    let v = [0.25 + 0.025 * (frame - 1) as f32, 0.5, 0.125];
    std::array::from_fn(|r| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2])
}

fn close(a: [f32; 3], b: [f32; 3], tol: f32) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol)
}

fn pixel(rgba: &[f32], w: u32, x: u32, y: u32) -> [f32; 3] {
    let o = ((y * w + x) * 4) as usize;
    assert_eq!(rgba[o + 3], 1.0, "alpha at ({x},{y})");
    [rgba[o], rgba[o + 1], rgba[o + 2]]
}

#[test]
fn the_plugin_is_loaded_and_a_library_of_another_interface_is_skipped_with_its_reason() {
    let s = setup();
    let loaded = format_plugins::loaded();
    assert_eq!(loaded.len(), 1, "{:?}", loaded.iter().map(|l| &l.path).collect::<Vec<_>>());
    assert_eq!((loaded[0].name.as_str(), loaded[0].version.as_str()), ("Test chart", "1.2"));
    assert_eq!(format_plugins::extensions(), ["mov", "tchart", "tchartbad", "tchartno", "tchartrgb"]);
    let failed = format_plugins::failed();
    assert_eq!(failed.len(), 1, "{failed:?}");
    assert_eq!(failed[0].0, s.other);
    assert!(failed[0].1.contains("interface version 1"), "{}", failed[0].1);
    // the same in one answer, for a window: the places searched, what loaded, what was skipped
    let st = format_plugins::status();
    assert!(st.places[0].ends_with(format_plugins::FOLDER), "{:?}", st.places);
    assert_eq!(&st.places[1..], [loaded[0].path.clone(), s.other.clone()]);
    assert_eq!((st.loaded.len(), st.skipped.len()), (1, 1));
    assert_eq!(st.loaded[0].interface, 3);
    assert!(st.loaded[0].extensions.contains(&"tchart".to_string()));
}

#[test]
fn a_mosaic_clip_reads_as_a_clip_with_its_details_and_developed_pixels() {
    let path = clip("chart.tchart");
    assert!(adam_engine::is_video_path(&path) && adam_engine::is_timeline_read(&path) && adam_engine::is_kit_clip(&path));
    let (format, frames, fps, w, h) = adam_engine::clip_summary(&path).unwrap();
    assert_eq!((format.as_str(), frames, fps, w, h), ("Test chart, mosaic", 5, 25.0, 60, 44));
    let d = adam_engine::clip_details(&path);
    let has = |k: &str, v: &str| d.iter().any(|(a, b)| a == k && b == v);
    assert!(has("format", "Test chart, mosaic") && has("size", "60 × 44") && has("frames", "5") && has("timecode", "10:00:00:00"), "{d:?}");
    assert!(has("plugin", "Test chart 1.2") && has("lens", "50 mm") && has("output", "linear ACEScg (from lin_rec709_scene), float"), "{d:?}");

    let mut k = adam_engine::KitClip::open(Path::new(&path)).unwrap();
    assert_eq!(k.fps(), 25.0);
    for frame in [1, 3, 5] {
        let (w, h, rgba) = k.frame(frame).unwrap();
        assert_eq!((w, h, rgba.len()), (60, 44, 60 * 44 * 4));
        for (x, y) in [(0, 0), (59, 43), (30, 20), (1, 42)] {
            let v = pixel(&rgba, w, x, y);
            assert!(close(v, mosaic_colour(frame), 1e-5), "frame {frame} ({x},{y}): {v:?}, {:?} expected", mosaic_colour(frame));
        }
    }
    assert!(k.frame(6).is_err() && k.frame(0).is_err());
}

#[test]
fn an_rgb_clip_comes_converted_from_its_colour_space() {
    let path = clip("chart.tchartrgb");
    let (format, frames, _, w, h) = adam_engine::clip_summary(&path).unwrap();
    // stored 32 x 18 with pixels 1.5 times as wide as tall: 32 x 12 in square pixels
    assert_eq!((format.as_str(), frames, w, h), ("Test chart, RGB", 5, 32, 12));
    // said in the details, and only then
    let line = |file: &str| adam_engine::clip_details(&clip(file)).into_iter().find(|(k, _)| k == "pixel aspect").map(|(_, v)| v);
    assert_eq!(line("chart.tchartrgb").as_deref(), Some("1.5 (brought to square pixels)"));
    assert_eq!(line("chart.tchart"), None);
    let m = format_plugins::to_acescg("lin_ap0_scene").unwrap();
    let mut k = adam_engine::KitClip::open(Path::new(&path)).unwrap();
    // a row in square pixels covers 1.5 stored rows: the mean of their numbers, by area
    let stored_row = |y: u32| {
        let (a, b) = (y as f32 * 1.5, (y + 1) as f32 * 1.5);
        (a.floor() as u32..b.ceil() as u32).map(|r| r as f32 * (((r + 1) as f32).min(b) - (r as f32).max(a))).sum::<f32>() / 1.5
    };
    for frame in [1, 4] {
        let (w, h, rgba) = k.frame(frame).unwrap();
        assert_eq!((w, h), (32, 12));
        for (x, y) in [(0u32, 0u32), (31, 11), (7, 7)] {
            let v = [x as f32 / 32.0, stored_row(y) / 18.0, (frame - 1) as f32 / 10.0];
            let want: [f32; 3] = std::array::from_fn(|r| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2]);
            // (the plugin's values are halves)
            assert!(close(pixel(&rgba, w, x, y), want, 2e-3), "frame {frame} ({x},{y}): {:?}, {want:?} expected", pixel(&rgba, w, x, y));
        }
    }
}

#[test]
fn readers_on_many_threads_never_exceed_the_reads_the_clip_allows() {
    // the plugin fails a read that runs beside two others
    let path = clip("chart.tchart");
    std::thread::scope(|s| {
        for t in 0..6 {
            let path = &path;
            s.spawn(move || {
                let mut k = adam_engine::KitClip::open(Path::new(path)).unwrap();
                for i in 0..10 {
                    let frame = 1 + (t + i) % 5;
                    let (w, _, rgba) = k.frame(frame).unwrap_or_else(|e| panic!("thread {t}, frame {frame}: {e:#}"));
                    assert!(close(pixel(&rgba, w, 10, 10), mosaic_colour(frame), 1e-5), "thread {t}, frame {frame}");
                }
            });
        }
    });
}

#[test]
fn a_file_the_plugin_refuses_goes_to_the_other_readers_and_a_damaged_one_says_why() {
    setup();
    // an extension only the plugin lists: a clip by its name, the refusal comes when it is read
    let stray = clip("stray.tchartno");
    assert!(adam_engine::is_video_path(&stray));
    let e = format!("{:#}", adam_engine::clip_summary(&stray).err().unwrap());
    assert!(e.contains("no format plugin reads this file"), "{e}");
    let e = format!("{:#}", adam_engine::clip_summary(&clip("torn.tchartbad")).err().unwrap());
    assert!(e.contains("the chart is torn") && e.contains("Test chart"), "{e}");
    // an extension the movie decoders read too: the plugin is asked first
    let mine = clip("chart.mov");
    assert!(adam_engine::is_kit_clip(&mine));
    assert_eq!(adam_engine::clip_summary(&mine).unwrap().0, "Test chart, mosaic");
    let (_, _, rgba) = adam_engine::KitClip::open(Path::new(&mine)).unwrap().frame(2).unwrap();
    assert!(close(pixel(&rgba, 60, 5, 5), mosaic_colour(2), 1e-5));
    // not the plugin's: left to the movie decoders (which refuse this one: it is no film)
    let film = clip("film.mov");
    assert!(adam_engine::is_video_path(&film) && !adam_engine::is_kit_clip(&film));
    let e = format!("{:#}", adam_engine::clip_summary(&film).err().unwrap());
    assert!(!e.contains("format plugin") && !e.contains("Test chart"), "{e}");
    // a missing file of that extension is the movie decoders' to report
    assert!(!adam_engine::is_kit_clip(&clip("absent.mov")));
    // extensions Gear Comp reads itself, and unknown ones, are not the plugins'
    assert!(!adam_engine::is_kit_clip(&clip("picture.exr")) && !adam_engine::is_video_path(&clip("notes.txt")));
}

#[test]
fn a_camera_clip_no_plugin_reads_says_a_format_add_on_is_needed() {
    let other = setup().other.file_name().unwrap().to_string_lossy().into_owned();
    // (the files need not exist: nothing here can open them)
    for (name, format) in [("shot.braw", "Blackmagic RAW"), ("A001_C002.R3D", "RED R3D")] {
        let path = clip(name);
        // still a clip, and one with no choice of input space, as when a plugin reads it
        assert!(adam_engine::is_video_path(&path) && adam_engine::is_timeline_read(&path) && adam_engine::is_kit_clip(&path));
        let opened = adam_engine::KitClip::open(Path::new(&path)).err().map(|e| format!("{e:#}"));
        for e in [format!("{:#}", adam_engine::clip_summary(&path).err().unwrap()), opened.unwrap()] {
            assert!(e.contains(&format!("{format} is read by a format add-on")), "{e}");
            // the library that could not be loaded is named, with its reason
            assert!(e.contains("Found but skipped") && e.contains(&other) && e.contains("interface"), "{e}");
        }
        assert!(adam_engine::clip_details(&path).is_empty());
    }
}

#[test]
fn a_numbered_pattern_of_a_plugins_files_stands_for_the_clip_of_its_first_file() {
    let dir = &setup().dir;
    for n in [8, 7, 12] {
        std::fs::write(dir.join(format!("take.{n:04}.tchart")), b"x").unwrap();
    }
    // every way a Read writes a pattern; the first file there is, written as the pattern was
    for pattern in ["take.####.tchart", "take.%04d.tchart", "take.$F4.tchart", "take.@@@@.tchart"] {
        let file = adam_engine::pattern_clip_file(&clip(pattern), &clip(pattern)).expect("a plugin's pattern").unwrap();
        assert_eq!(file, clip("take.0007.tchart"), "{pattern}");
    }
    // the folder stays as written (a variable, a relative folder): only the files are looked for where they are
    assert_eq!(adam_engine::pattern_clip_file("$SHOT/take.####.tchart", &clip("take.####.tchart")).unwrap().unwrap(), "$SHOT/take.0007.tchart");
    // that file opens as the plugin's clip
    assert_eq!(adam_engine::clip_summary(&clip("take.0007.tchart")).unwrap().1, 5);
    // no file at all: said as for any sequence
    let e = adam_engine::pattern_clip_file(&clip("none.####.tchart"), &clip("none.####.tchart")).unwrap().unwrap_err().to_string();
    assert!(e.contains("sequence not found"), "{e}");
    // a camera format with no plugin loaded for it is still a clip's pattern
    assert!(adam_engine::pattern_clip_file(&clip("shot.####.braw"), &clip("shot.####.braw")).unwrap().is_err());
    // not a plugin's files, or not a pattern: nothing changes
    assert!(adam_engine::pattern_clip_file(&clip("plate.####.exr"), &clip("plate.####.exr")).is_none());
    assert!(adam_engine::pattern_clip_file(&clip("chart.tchart"), &clip("chart.tchart")).is_none());
}

/// A frame of a plugin's clip the read-ahead cannot read says why (`video_prefetch::failed`), as a
/// movie's does: it never reaches the cache, and playback waiting for it stood still for ever with
/// nothing said.
#[test]
fn a_frame_the_read_ahead_cannot_read_says_why() {
    use adam_engine::video_prefetch;
    setup();
    let path = clip("chart.tchart");
    // the clip has 5 frames: frame 9 does not read
    let plan = video_prefetch::Plan {
        path: path.clone(),
        frames: vec![9],
        space: adam_engine::image_io::InputSpace::AcesCg,
        level: 1,
        raw: true,
        full: (64, 24),
        at_once: 0,
        fill: false,
    };
    video_prefetch::request(plan);
    let t0 = std::time::Instant::now();
    let why = loop {
        if let Some(why) = video_prefetch::failed(&path, 9) {
            break why;
        }
        assert!(t0.elapsed() < std::time::Duration::from_secs(30), "frame 9 never said why it is missing");
        std::thread::sleep(std::time::Duration::from_millis(20));
    };
    assert!(why.contains("out of range"), "{why}");
    assert!(video_prefetch::failed(&path, 1).is_none());
}
