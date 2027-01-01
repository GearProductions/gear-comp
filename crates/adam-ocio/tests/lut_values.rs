//! LUT files with NaN and infinite entries give what the C++ OpenColorIO 2.5.2 library gave.

use adam_ocio::ops::{self, Interp, Spec};
use adam_ocio::plan;

/// The identity on two entries a side, but for the blue of its pure green.
fn lut(name: &str, green_blue: &str) -> String {
    let path = std::env::temp_dir().join(format!("adam-lut-values-{}-{name}.cube", std::process::id()));
    std::fs::write(&path, format!("LUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 {green_blue}\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n")).unwrap();
    path.to_string_lossy().into_owned()
}

#[test]
fn a_3d_lut_with_nan_or_infinities_gives_numbers() {
    // on the entry itself, halfway to yellow (blue 0), and halfway to cyan (blue 1)
    let colours = [[0.0, 1.0, 0.0], [0.5, 1.0, 0.0], [0.0, 1.0, 0.5]];
    let half = f32::MAX / 2.0;
    for (name, entry, blue) in [("nan", "nan", [0.0, 0.0, 0.5]), ("inf", "inf", [f32::MAX, half, half]), ("ninf", "-inf", [-f32::MAX, -half, -half])] {
        let path = lut(name, entry);
        for interp in [Interp::Default, Interp::Tetrahedral] {
            let spec = Spec::File { path: path.clone(), cccid: String::new(), interp, inverse: false };
            let mut rgba: Vec<f32> = colours.iter().flat_map(|c| [c[0], c[1], c[2], 1.0]).collect();
            ops::apply_parallel(None, &spec, &mut rgba).unwrap();
            let card = plan::build(None, &spec, false).unwrap();
            for (k, c) in colours.iter().enumerate() {
                let near = |got: f32| (got - blue[k]).abs() <= blue[k].abs() * 1e-6;
                assert!(near(rgba[k * 4 + 2]), "{entry} {interp:?} {c:?}: {} instead of {}", rgba[k * 4 + 2], blue[k]);
                assert!(near(card.apply(*c)[2]), "{entry} {interp:?} {c:?} on the card: {} instead of {}", card.apply(*c)[2], blue[k]);
            }
        }
        std::fs::remove_file(&path).unwrap();
    }
}
