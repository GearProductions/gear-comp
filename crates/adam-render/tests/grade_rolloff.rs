//! The Highlight Rolloff of a ColorCorrect (engine with a graphics card or the processor renderer;
//! skipped without one): off, or below the threshold, the image to the bit; above it the light keeps
//! rising, slower and slower, and never passes white; a strong colour goes towards white, less so
//! when its hue is kept.

use adam_engine::kernel::KernelParams;
use adam_engine::{Engine, GradeParams, NodeKind};

const W: usize = 512;

struct Shot {
    e: Engine,
    plate: usize,
    grade: usize,
}

/// A ramp of light from 0 to about 60, `color` times it.
fn shot(color: [f32; 3]) -> Option<Shot> {
    let (mut e, _, _) = adam_render::headless_engine(256).ok()?;
    let [r, g, b] = color;
    let src = format!("// @input none\nfn kernel(p: vec2<i32>) -> vec4<f32> {{\n    return vec4<f32>(vec3<f32>({r:?}, {g:?}, {b:?}) * pow(f32(p.x) / 256.0, 6.0), 1.0);\n}}\n");
    let mut kp = KernelParams::with_source(&src);
    (kp.width, kp.height) = (W as u32, 4);
    let plate = e.graph.add("Plate", NodeKind::Kernel(Box::new(kp)), vec![None], [0.0, 0.0]);
    let grade = e.graph.add("ColorCorrect1", NodeKind::ColorGrade(Box::default()), vec![Some(plate), None], [0.0, 100.0]);
    Some(Shot { e, plate, grade })
}

impl Shot {
    fn rolled(&mut self, gp: GradeParams) -> Vec<[f32; 4]> {
        self.e.graph.get_mut(self.grade).unwrap().kind = NodeKind::ColorGrade(Box::new(gp));
        self.pixels(self.grade)
    }

    fn pixels(&mut self, n: usize) -> Vec<[f32; 4]> {
        self.e.graph.rehash(&self.e.sources);
        self.e.read_pixels(n, "rgba", 0, 0, W as i32, 1).2
    }
}

fn rolloff() -> GradeParams {
    GradeParams { rolloff: 1.0, rolloff_start: 0.6, ..Default::default() }
}

#[test]
fn white_light_rises_slower_and_never_passes_white() {
    let Some(mut s) = shot([1.0; 3]) else { return };
    let input = s.pixels(s.plate);
    assert!(s.rolled(GradeParams { rolloff: 0.0, ..rolloff() }) == input, "off: the image to the bit");
    let out = s.rolled(rolloff());
    for (a, b) in input.iter().zip(&out) {
        if a[0] < 0.599 {
            assert!(a == b, "below the threshold: {a:?} {b:?}");
        }
        assert!(b[0] <= 1.002 && b[0] <= a[0] + 1e-3, "{a:?} {b:?}");
    }
    // always rising, white still white, and no step at the threshold
    assert!(out.windows(2).all(|p| p[1][0] >= p[0][0] - 1e-3));
    assert!(out[W - 1][0] > 0.98 && out.iter().all(|p| (p[0] - p[2]).abs() < 3e-3));
    let near = input.iter().position(|p| p[0] > 0.62).unwrap();
    assert!((out[near][0] - input[near][0]).abs() < 5e-3);
    // half of it: half-way
    let half = s.rolled(GradeParams { rolloff: 0.5, ..rolloff() });
    assert!((half[W - 1][0] / ((input[W - 1][0] + out[W - 1][0]) / 2.0) - 1.0).abs() < 2e-3);
}

/// Colours no Rec.709 screen shows (a green, a blue of the ACEScg primaries): no edge either where
/// the light passes the threshold, and a strong light still goes towards white.
#[test]
fn no_step_for_a_colour_outside_rec709() {
    for color in [[0.0, 1.0, 0.0], [0.02, 0.05, 1.0]] {
        let Some(mut s) = shot(color) else { return };
        let (input, out) = (s.pixels(s.plate), s.rolled(rolloff()));
        // the strongest of its Rec.709 colours: 1.14 or 1.15 times this one
        let near: Vec<usize> = (0..W).filter(|&i| (0.45..0.55).contains(&input[i][1].max(input[i][2]))).collect();
        assert!(near.len() > 5);
        for i in near {
            assert!((0..3).all(|c| (out[i][c] - input[i][c]).abs() < 0.02), "{:?} {:?}", input[i], out[i]);
        }
        assert!(out[W - 1][0] > 0.3 && out[W - 1].iter().all(|v| *v <= 1.002), "{:?}", out[W - 1]);
    }
}

/// The sun of an EXR, some stops up, at the firmest: white, not back down at the threshold.
#[test]
fn the_strongest_light_is_white() {
    let Some(mut s) = shot([1000.0; 3]) else { return };
    let out = s.rolled(GradeParams { exposure: 5.0, rolloff_start: 0.8, rolloff_firmness: 6.0, ..rolloff() });
    assert!(out.windows(2).all(|p| p[1][0] >= p[0][0] - 1e-3) && out[W - 1][0] > 0.99, "{:?}", out[W - 1]);
}

#[test]
fn a_strong_red_goes_to_white_unless_its_hue_is_kept() {
    let Some(mut s) = shot([1.0, 0.25, 0.1]) else { return };
    let blue = |p: &[f32; 4]| p[2] / p[0];
    let (input, own, kept) = (s.pixels(s.plate), s.rolled(rolloff()), s.rolled(GradeParams { rolloff_hue: 1.0, rolloff_whiten: 0.0, ..rolloff() }));
    let last = W - 1;
    assert!(blue(&own[last]) > 3.0 * blue(&input[last]), "{:?}", own[last]);
    assert!((blue(&kept[last]) - blue(&input[last])).abs() < 0.01, "{:?}", kept[last]);
    let white = s.rolled(GradeParams { rolloff_hue: 1.0, rolloff_whiten: 1.0, ..rolloff() });
    assert!(blue(&white[last]) > 0.98, "{:?}", white[last]);
}
