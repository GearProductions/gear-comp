//! The Volumes of a ColorCorrect (engine with a graphics card or the processor renderer; skipped
//! without one): at 0 the image to the bit; the small shapes and the large ones stand out more,
//! each with its own setting; the colour of a pixel stays; bright areas are spared and a flat image
//! does not change; the exposure of the same node does not count as a shape.

use adam_engine::kernel::KernelParams;
use adam_engine::{Engine, GradeParams, NodeKind};

const W: usize = 512;
const H: usize = 300;

struct Shot {
    e: Engine,
    plate: usize,
    grade: usize,
}

/// `light`: the light at (x, y), in WGSL; the colour is always the same red-brown.
fn shot(light: &str) -> Option<Shot> {
    let (mut e, _, _) = adam_render::headless_engine(256).ok()?;
    let src = format!("// @input none\nfn kernel(p: vec2<i32>) -> vec4<f32> {{\n    let x = f32(p.x); let y = f32(p.y);\n    return vec4<f32>(vec3<f32>(1.0, 0.5, 0.25) * ({light}), 1.0);\n}}\n");
    let mut kp = KernelParams::with_source(&src);
    (kp.width, kp.height) = (W as u32, H as u32);
    let plate = e.graph.add("Plate", NodeKind::Kernel(Box::new(kp)), vec![None], [0.0, 0.0]);
    let grade = e.graph.add("ColorCorrect1", NodeKind::ColorGrade(Box::default()), vec![Some(plate), None], [0.0, 100.0]);
    Some(Shot { e, plate, grade })
}

impl Shot {
    fn graded(&mut self, gp: GradeParams) -> Vec<[f32; 4]> {
        self.e.graph.get_mut(self.grade).unwrap().kind = NodeKind::ColorGrade(Box::new(gp));
        self.pixels(self.grade)
    }

    fn pixels(&mut self, n: usize) -> Vec<[f32; 4]> {
        self.e.graph.rehash(&self.e.sources);
        self.e.read_pixels(n, "rgba", 0, 0, W as i32, H as i32).2
    }
}

fn volumes(small: f32, large: f32) -> GradeParams {
    GradeParams { volumes: [small, large], volumes_size: [12.0, 120.0], ..Default::default() }
}

/// How much the light goes up and down along the middle row, in stops, over a period of `step`
/// pixels: the mean of the largest less the smallest.
fn swing(px: &[[f32; 4]], step: usize) -> f32 {
    let row: Vec<f32> = (0..W).map(|x| px[H / 2 * W + x][0].max(1e-6).log2()).collect();
    let spans: Vec<f32> =
        row.chunks_exact(step).map(|c| c.iter().fold(f32::MIN, |a, v| a.max(*v)) - c.iter().fold(f32::MAX, |a, v| a.min(*v))).collect();
    spans.iter().sum::<f32>() / spans.len() as f32
}

#[test]
fn each_scale_has_its_setting() {
    // small shapes, 8 pixels wide
    let Some(mut s) = shot("0.15 * (1.0 + 0.2 * sin(x * 0.785398))") else { return };
    let input = s.pixels(s.plate);
    assert!(s.graded(volumes(0.0, 0.0)) == input, "at 0: the image to the bit");
    let before = swing(&input, 8);
    let small = s.graded(volumes(1.0, 0.0));
    let large = s.graded(volumes(0.0, 1.0));
    assert!(swing(&small, 8) > before * 1.6, "{before} -> {}", swing(&small, 8));
    assert!((swing(&large, 8) / before - 1.0).abs() < 0.1, "{before} -> {}", swing(&large, 8));
    assert!(swing(&s.graded(volumes(-1.0, 0.0)), 8) < before * 0.5, "below 0: smoother");
    // the colour of every pixel stays
    assert!(small.iter().all(|p| (p[1] / p[0] - 0.5).abs() < 2e-3 && (p[2] / p[0] - 0.25).abs() < 2e-3));
    // large shapes, 128 pixels wide
    let Some(mut s) = shot("0.15 * (1.0 + 0.3 * sin(x * 0.0490874))") else { return };
    let before = swing(&s.pixels(s.plate), 128);
    let large = s.graded(volumes(0.0, 1.0));
    assert!(swing(&large, 128) > before * 1.3, "{before} -> {}", swing(&large, 128));
}

#[test]
fn flat_and_bright_areas_are_left_alone() {
    let Some(mut s) = shot("0.2") else { return };
    let flat = s.graded(volumes(2.0, 2.0));
    assert!(flat.iter().all(|p| (p[0] - 0.2).abs() < 2e-4), "a flat image");
    // the exposure of the node is not a shape: one stop, no more
    let lit = s.graded(GradeParams { exposure: 1.0, ..volumes(2.0, 2.0) });
    assert!(lit.iter().all(|p| (p[0] - 0.4).abs() < 1e-3), "{:?}", lit[0]);
    let Some(mut s) = shot("2.0 * (1.0 + 0.2 * sin(x * 0.785398))") else { return };
    let input = s.pixels(s.plate);
    let kept = s.graded(GradeParams { volumes_protect: 1.0, ..volumes(1.0, 1.0) });
    assert!(kept.iter().zip(&input).all(|(a, b)| a[0] <= b[0] * 1.001), "a bright area went up");
    let free = s.graded(GradeParams { volumes_protect: 0.0, ..volumes(1.0, 1.0) });
    assert!(free.iter().zip(&input).any(|(a, b)| a[0] > b[0] * 1.05));
}
