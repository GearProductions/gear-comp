//! OpenColorIO 2.5.2 answers for every colour space and view of a built-in config in both
//! directions, colour corrections, and what the config offers.
//!
//! `reference/answers.f32`: for each transform of `transforms`, the RGB of each of `COLOURS` (f32,
//! little endian). `reference/config.txt`: `listing` of the same config. `reference/grading.f32`:
//! the answers for `reference/grading.ocio` from opencolorio-rs 1.1.0 (OpenColorIO 2.6,
//! where video hue curves multiply the luma by the gains).

use adam_ocio::ops::{self, ConfigInfo, Spec};

const CONFIG: &str = "ocio://cg-config-v4.0.0_aces-v2.0_ocio-v2.5";

const GRADING: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/reference/grading.ocio");

const COLOURS: [[f32; 3]; 12] = [
    [0.0, 0.0, 0.0],
    [0.18, 0.18, 0.18],
    [1.0, 1.0, 1.0],
    // near white, where the inverse of a view is steep
    [0.999, 0.9985, 0.9992],
    [0.95, 0.97, 0.9],
    [0.02, 0.4, 0.8],
    [0.7, 0.05, 0.001],
    [1e-6, 3e-5, 6e-8],
    [-0.05, 0.3, -0.7],
    [-2.0, -0.1, -30.0],
    [12.0, 3.5, 40.0],
    [65504.0, 900.0, 16000.0],
];

/// From scene_linear to each colour space, and back.
fn spaces(info: &ConfigInfo) -> Vec<Spec> {
    let to = |src: &str, dst: &str| Spec::ColorSpace { src: src.into(), dst: dst.into() };
    info.colorspaces.iter().flat_map(|c| [to("scene_linear", &c.name), to(&c.name, "scene_linear")]).collect()
}

fn transforms(info: &ConfigInfo) -> Vec<Spec> {
    let lin = || "scene_linear".to_string();
    let mut specs = spaces(info);
    for (display, views) in &info.displays {
        for view in views {
            for inverse in [false, true] {
                specs.push(Spec::DisplayView { src: lin(), display: display.clone(), view: view.clone(), inverse });
            }
        }
    }
    for (slope, offset, power, sat) in [([1.3, 0.9, 1.1], [0.02, -0.05, 0.1], [1.2, 0.8, 1.5], 1.4), ([2.0; 3], [0.1; 3], [1.0; 3], 0.5)] {
        for inverse in [false, true] {
            specs.push(Spec::Cdl { slope, offset, power, sat, inverse });
        }
    }
    specs
}

/// What the config offers, one line each.
fn listing(info: &ConfigInfo) -> String {
    let mut s = format!("{} {}\n", info.name, info.family_separator);
    for c in &info.colorspaces {
        s += &format!("{} | {} | {} | {} | data {} linear {} display {}\n", c.name, c.family, c.categories.join(", "), c.aliases.join(", "), c.is_data, c.linear, c.display);
    }
    for (role, space) in &info.roles {
        s += &format!("role {role}: {space}\n");
    }
    s += &format!("looks: {}\n", info.looks.join(", "));
    for (display, views) in &info.displays {
        s += &format!("display {display}: {}\n", views.join(", "));
    }
    s
}

fn compare(config: &str, specs: &[Spec], answers: &[u8]) {
    let want: Vec<f32> = answers.as_chunks().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    let want = want.as_chunks::<3>().0.as_chunks::<{ COLOURS.len() }>().0;
    assert_eq!(want.len(), specs.len());
    // relative to the largest component. Powers and logarithms are the platform's own, and the
    // answers were recorded on Windows: elsewhere, half a step of a half float.
    let tolerance = if cfg!(windows) { 1e-6 } else { 2.4e-4 };
    let mut wrong = Vec::new();
    for (spec, want) in specs.iter().zip(want) {
        let mut px = COLOURS.map(|c| [c[0], c[1], c[2], 0.5]);
        ops::apply_parallel(Some(config), spec, px.as_flattened_mut()).unwrap();
        for ((colour, got), want) in COLOURS.iter().zip(&px).zip(want) {
            let largest = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            if got[..3].iter().zip(want).any(|(g, w)| (g - w).abs() > tolerance * largest) || got[3] != 0.5 {
                wrong.push(format!("{spec:?} at {colour:?}: {got:?}, OpenColorIO {want:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{} differences\n{}", wrong.len(), wrong.join("\n"));
}

#[test]
fn transforms_match_opencolorio() {
    compare(CONFIG, &transforms(&ops::config_info(CONFIG).unwrap()), include_bytes!("reference/answers.f32"));
}

#[test]
fn tone_and_hue_curve_grading_matches_opencolorio() {
    compare(GRADING, &spaces(&ops::config_info(GRADING).unwrap()), include_bytes!("reference/grading.f32"));
}

#[test]
fn config_lists_what_opencolorio_lists() {
    let want = include_str!("reference/config.txt").replace("\r\n", "\n");
    assert_eq!(listing(&ops::config_info(CONFIG).unwrap()), want);
    assert_eq!(adam_ocio::default_display_view(CONFIG).unwrap().1, "ACES 2.0 - SDR 100 nits (Rec.709)");
}

/// Two LUTs that differ only in their values: OpenColorIO's cache took one for the other.
#[test]
fn luts_of_the_same_size_and_range_are_told_apart() {
    let dir = std::env::temp_dir().join(format!("adam_ocio_two_luts_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (name, power) in [("a.cube", 2.0f32), ("b.cube", 0.5)] {
        let path = dir.join(name);
        let rows: String = (0..33).map(|i| (i as f32 / 32.0).powf(power)).map(|v| format!("{v} {v} {v}\n")).collect();
        std::fs::write(&path, format!("LUT_1D_SIZE 33\n{rows}")).unwrap();
        let spec = Spec::File { path: path.to_string_lossy().into(), cccid: String::new(), interp: ops::Interp::Default, inverse: false };
        let got = adam_ocio::plan::build(None, &spec, false).unwrap().apply([0.5; 3])[0];
        assert!((got - 0.5f32.powf(power)).abs() < 1e-4, "{name}: {got}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
