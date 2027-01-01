//! Kernels' pipelines made on a thread of their own (`Engine::compile_kernels_away`), on the
//! processor (skipped without one): they are made while the caller goes on, an unknown name is
//! left out, and what is evaluated afterwards gives what it gave before.

use adam_core::TileCoord;
use adam_engine::{ConstantParams, NodeKind, RGBA};

#[test]
fn kernels_made_away_are_ready_and_used() {
    let Ok((mut e, _, _)) = adam_render::headless_engine_on(Some(256), Some("cpu")) else {
        eprintln!("no processor device: skipped");
        return;
    };
    assert!(!e.kernel_ready("k_fill") && !e.kernel_ready("no_such_kernel"));
    e.compile_kernels_away(&["k_fill", "no_such_kernel"]);
    let t0 = std::time::Instant::now();
    while !e.kernel_ready("k_fill") {
        assert!(t0.elapsed().as_secs() < 300, "never made");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(!e.kernel_ready("no_such_kernel"));
    // asked again: nothing left to make
    e.compile_kernels_away(&["k_fill"]);
    let n =
        e.graph.add("c", NodeKind::Constant(Box::new(ConstantParams { color: [0.25, 0.5, 0.75, 1.0], width: 64, height: 64 })), vec![], [0.0, 0.0]);
    e.graph.rehash(&e.sources);
    e.begin_frame();
    let r = e.eval(n, RGBA, 0, &[TileCoord { tx: 0, ty: 0 }]);
    e.end_frame();
    let words = e.read_tiles_half(&r);
    let rg = words[0][0];
    let (red, green) = (half::f16::from_bits(rg as u16).to_f32(), half::f16::from_bits((rg >> 16) as u16).to_f32());
    assert_eq!((red, green), (0.25, 0.5));
}
