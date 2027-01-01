//! A value past the half range is stored as the largest half, 65504, by the card's kernels and by a
//! Kernel node's code: it became an infinity, which a blur or a grade below spread. Engine with a
//! graphics card; skipped without one.
use adam_engine::kernel::KernelParams;
use adam_engine::{NodeKind, RGBA};

#[test]
fn values_past_the_half_range_are_stored_as_the_largest_half() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let mut kp = KernelParams::with_source("// @input none\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return vec4<f32>(1e5, -1e5, 2.0, 1.0);\n}\n");
    (kp.width, kp.height) = (64, 64);
    let gen = e.graph.add("Gen", NodeKind::Kernel(Box::new(kp)), vec![None], [0.0, 0.0]);
    // a Grade multiplying by 100000: 2 → 200000
    let grade = e.graph.add("Grade1", NodeKind::Grade, vec![Some(gen)], [0.0, 100.0]);
    e.graph.get_mut(grade).unwrap().params[4] = 1e5;
    e.set_frame(1);
    assert_eq!(e.read_pixels(gen, RGBA, 3, 3, 4, 4).2[0], [65504.0, -65504.0, 2.0, 1.0]);
    let g = e.read_pixels(grade, RGBA, 3, 3, 4, 4).2[0];
    assert_eq!(&g[..3], &[65504.0, -65504.0, 65504.0], "{g:?}");
}
