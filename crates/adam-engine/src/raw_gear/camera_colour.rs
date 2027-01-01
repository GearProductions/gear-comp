//! Camera matrices for medium-format backs the decoding library has none for (the picture then
//! shows the sensor's own colours: a cyan sky, magenta orange) or only a generic one.
//!
//! Each matrix was fitted on real files of its back against a reference rendering of the same
//! files (linear curve, the back's default profile, its white balance), on the flat parts of the
//! pictures: balanced camera RGB → XYZ D65, (1, 1, 1) held at D65 exactly, as the DNG
//! specification (1.6, ch. 6) splits a camera's colour into a balance and a matrix. Ridge
//! regression (A. E. Hoerl, R. W. Kennard, Technometrics 12 (1), 1970) towards the mean of the
//! backs fitted on a colour chart keeps each matrix's condition number under 3.5, the order of the
//! matrices the library has: a matrix fitted freely on a few scenes of few colours has a condition
//! number up to 27, amplifies the noise and goes wrong on other scenes. Kept only where every file
//! of the back came closer to the reference (CIEDE2000, median and 90th percentile).
//! Stored as XYZ → camera, as the library gives them: for the sensor's own values, not balanced.
//! The fit gives the matrix of the balanced values, which sets the colours but not the scale of
//! each channel; that scale is what turns a balance into a temperature and a tint (and back, under
//! the Temp and Tint sliders). It is set so that the as-shot balance of the files fitted on (all
//! taken in daylight or under flash) is the white of D55, the photographers' daylight: their
//! "As Shot" then reads about 5500 K, tint 0, where it read the sliders' ends.
//!
//! The P45+ has the P45's sensor and takes its colour; its files' as-shot balance leaves a green
//! cast (cyan-green clouds), the same whichever matrix renders them: red and blue are raised by
//! the factors that bring its pictures closest to the reference (CIEDE2000 median 6.9 → 1.9).
//! Measured on one scene: to check on others.

use crate::raw::RawMeta;

/// (make starts with, model, XYZ → camera).
#[allow(clippy::approx_constant)] // measured values, one of which happens to be near 1/π
const TABLE: [(&str, &str, [[f64; 3]; 3]); 7] = [
    ("Phase One", "IQ3 100MP", [[0.31830, 0.02524, -0.03659], [-0.64221, 1.34384, 0.24475], [-0.17723, 0.35033, 0.59952]]),
    ("Phase One", "IQ150", [[0.42002, -0.00801, -0.03966], [-0.91276, 1.44392, 0.38898], [-0.32138, 0.37586, 0.67261]]),
    ("Phase One", "IQ4 150MP", [[0.35364, 0.02817, -0.06964], [-0.49965, 1.36317, 0.10259], [-0.11879, 0.32470, 0.47039]]),
    ("Phase One", "iXM-100", [[0.56930, -0.20363, -0.04307], [-0.01322, 0.86031, 0.13981], [0.16359, 0.01023, 0.51621]]),
    ("Phase One", "P45", [[0.70406, -0.13899, -0.06495], [-0.18138, 1.09484, 0.07121], [0.29070, 0.00757, 0.38101]]),
    ("Leaf", "Credo 40", [[0.97724, 0.00616, -0.23421], [-0.25400, 1.24711, -0.00523], [0.17989, 0.20014, 0.35018]]),
    ("Phase One", "P45+", [[0.59675, -0.11781, -0.05505], [-0.18138, 1.09484, 0.07121], [0.33624, 0.00875, 0.44069]]),
];

/// (make starts with, model, factors of the file's as-shot balance).
const BALANCE: [(&str, &str, [f32; 3]); 1] = [("Phase One", "P45+", [1.04, 1.0, 1.07])];

/// The entry of `make` / `model` in `table` (the model exactly: a P45+ is not a P45).
fn entry_of<T: Copy>(table: &[(&str, &str, T)], make: &str, model: &str) -> Option<T> {
    let model = model.trim();
    table.iter().find(|(m, n, _)| make.trim().starts_with(m) && model == *n).map(|(_, _, x)| *x)
}

fn matrix_of(make: &str, model: &str) -> Option<[[f64; 3]; 3]> {
    entry_of(&TABLE, make, model)
}

/// `meta` with its back's matrix from the table, if it has one, and its as-shot balance corrected
/// where the back's is known to be off; else as it was.
pub fn corrected(mut meta: RawMeta) -> RawMeta {
    if let Some(x) = matrix_of(&meta.make, &meta.model) {
        meta.xyz_to_cam = x;
    }
    if let Some(f) = entry_of(&BALANCE, &meta.make, &meta.model) {
        for (w, f) in meta.wb.iter_mut().zip(f) {
            *w *= f;
        }
    }
    meta
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every matrix: camera white (1, 1, 1) to D65 through the engine's own reading of it, and a
    /// condition number under 3.5.
    #[test]
    fn the_matrices_hold_white_and_are_tame() {
        let d65 = [0.3127 / 0.3290, 1.0, (1.0 - 0.3127 - 0.3290) / 0.3290];
        for (make, model, x) in TABLE {
            let meta = RawMeta {
                make: make.into(),
                model: model.into(),
                width: 2,
                height: 2,
                pos: [[0, 0], [1, 0], [0, 1], [1, 1]],
                wb: [1.0; 3],
                xyz_to_cam: x,
                iso: 100,
                shutter: String::new(),
                fnumber: 2.8,
                orientation: 1,
                bits: 14,
                linear: false,
            };
            let m = meta.cam_to_xyz();
            for (r, row) in m.iter().enumerate() {
                assert!((row.iter().sum::<f64>() - d65[r]).abs() < 1e-3, "{model}: row {r} {row:?}");
            }
            // the condition number from the singular values of m (eigenvalues of mᵀ m)
            let mut a = [[0f64; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    a[i][j] = (0..3).map(|k| m[k][i] * m[k][j]).sum();
                }
            }
            let (lo, hi) = eigen_range(a);
            let cond = (hi / lo).sqrt();
            assert!(cond < 3.5, "{model}: condition number {cond}");
        }
    }

    /// The smallest and largest eigenvalues of a symmetric 3 × 3, in closed form (O. K. Smith,
    /// "Eigenvalues of a symmetric 3 × 3 matrix", Commun. ACM 4 (4), 1961).
    fn eigen_range(a: [[f64; 3]; 3]) -> (f64, f64) {
        let q = (a[0][0] + a[1][1] + a[2][2]) / 3.0;
        let p1 = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
        let p2 = (a[0][0] - q).powi(2) + (a[1][1] - q).powi(2) + (a[2][2] - q).powi(2) + 2.0 * p1;
        let p = (p2 / 6.0).sqrt();
        let mut b = a;
        for (i, row) in b.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = (*v - if i == j { q } else { 0.0 }) / p;
            }
        }
        let det = b[0][0] * (b[1][1] * b[2][2] - b[1][2] * b[2][1]) - b[0][1] * (b[1][0] * b[2][2] - b[1][2] * b[2][0])
            + b[0][2] * (b[1][0] * b[2][1] - b[1][1] * b[2][0]);
        let phi = (det / 2.0).clamp(-1.0, 1.0).acos() / 3.0;
        let hi = q + 2.0 * p * phi.cos();
        let lo = q + 2.0 * p * (phi + 2.0 * std::f64::consts::PI / 3.0).cos();
        (lo, hi)
    }

    /// A P45+ is not a P45; another make or a back not in the table keeps its matrix.
    #[test]
    fn only_the_backs_of_the_table() {
        assert!(matrix_of("Phase One A/S", "P45").is_some());
        assert_ne!(matrix_of("Phase One A/S", "P45+"), matrix_of("Phase One A/S", "P45"));
        assert!(entry_of(&BALANCE, "Phase One A/S", "P45").is_none());
        assert!(entry_of(&BALANCE, "Phase One A/S", "P45+").is_some());
        assert!(matrix_of("Phase One A/S", "P65+").is_none());
        assert!(matrix_of("Phase One", "IQ3 100MP").is_some());
        assert!(matrix_of("Leaf", "Credo 40").is_some());
        assert!(matrix_of("Leaf", "Leaf Aptus 22").is_none());
        assert!(matrix_of("FUJIFILM", "GFX100 II").is_none());
    }
}
