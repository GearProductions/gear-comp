//! The tile pool lent in part for something else on the graphics card (an AI model) and taken
//! back (`Engine::lend_pool`), on a real card (skipped without one, and on the processor where
//! the pool is mapped and never lent): the images stay right through it, the tiles that were in
//! the lent buffers computed again.

use adam_engine::agent::{self, Catalog};
use adam_engine::{Engine, NodeKind};
use serde_json::json;
use std::path::Path;

fn catalog() -> Catalog {
    vec![("Grade", NodeKind::Grade)]
}

/// A float EXR of w x h with a different value in every pixel.
fn gradient_exr(path: &Path, w: usize, h: usize) {
    let mut px = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for x in 0..w {
            px.extend([x as f32 / w as f32, y as f32 / h as f32, (x + y) as f32 * 0.001, 1.0]);
        }
    }
    adam_exr::write_rgba(path, w, h, &px, false).unwrap();
}

fn pick(e: &mut Engine, id: usize, x: i64, y: i64) -> [f32; 4] {
    let v = agent::call(e, &catalog(), "pick_pixel", &json!({"id": id, "x": x, "y": y})).unwrap();
    serde_json::from_value(v["value"].clone()).unwrap()
}

#[test]
fn pool_lent_and_taken_back() {
    // three buffers of 1.5 GB: two can be lent
    let Ok((mut e, device, _)) = adam_render::headless_engine(4500) else { return };
    if adam_engine::soft_gpu::is_cpu(&device.adapter_info()) {
        return;
    }
    let (_, total) = e.pool_lent();
    assert!(total >= 3, "{total} pool buffers");
    let full = e.slots;
    let dir = std::env::temp_dir().join(format!("adam_elastic_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    gradient_exr(&dir.join("grad.exr"), 900, 700);
    let (src, keep) = e.read_file_as(&dir.join("grad.exr"), false).unwrap();
    let rd = e.graph.add("Grad", NodeKind::read(src, keep), vec![], [0.0, 0.0]);
    let gr = e.graph.add("Grade1", NodeKind::Grade, vec![Some(rd)], [0.0, 100.0]);
    e.graph.rehash(&e.sources);
    let spots = [(10, 10), (450, 350), (890, 690)];
    let want: Vec<[f32; 4]> = spots.iter().map(|&(x, y)| pick(&mut e, gr, x, y)).collect();
    let check = |e: &mut Engine, when: &str| {
        for (&(x, y), w) in spots.iter().zip(&want) {
            assert_eq!(pick(e, gr, x, y), *w, "{when}: pixel {x},{y}");
        }
    };

    // lent: fewer slots, the pool's generation changes (the viewer binds it again), the same image
    let gen = e.pool_generation;
    assert_eq!(e.lend_pool(2), 2);
    assert_eq!(e.pool_lent(), (2, total));
    assert!(e.slots < full && e.slots == (total as u32 - 2) * e.slots_per_buffer);
    assert!(e.used_slots() <= e.slots);
    assert_ne!(e.pool_generation, gen);
    check(&mut e, "lent");

    // taken back: the whole pool, the same image; the slots given back are taken first, so a
    // new node's tiles land in the buffers just taken back
    assert_eq!(e.lend_pool(0), 0);
    assert_eq!(e.slots, full);
    check(&mut e, "taken back");
    let gr2 = e.graph.add("Grade2", NodeKind::Grade, vec![Some(gr)], [0.0, 200.0]);
    e.graph.rehash(&e.sources);
    let want2: Vec<[f32; 4]> = spots.iter().map(|&(x, y)| pick(&mut e, gr2, x, y)).collect();
    let before = e.used_slots();

    // lent again while tiles are in the buffers lent: they go, the image is computed again
    assert_eq!(e.lend_pool(2), 2);
    assert!(e.used_slots() < before, "tiles of the lent buffers freed ({} then {})", before, e.used_slots());
    for (&(x, y), w) in spots.iter().zip(&want2) {
        assert_eq!(pick(&mut e, gr2, x, y), *w, "lent again: pixel {x},{y}");
    }
    check(&mut e, "lent again");

    // never the last buffer
    assert_eq!(e.lend_pool(total + 5), total - 1);
    check(&mut e, "one buffer left");
    assert_eq!(e.lend_pool(0), 0);
    check(&mut e, "whole pool");
    let _ = std::fs::remove_dir_all(&dir);
}
