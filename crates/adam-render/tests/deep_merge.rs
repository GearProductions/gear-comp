//! A layered graphic can have hundreds of Merge nodes on one path. Exercise the
//! compositor with a command-line sized stack, including the actual blend jobs.

use adam_core::TILE;
use adam_engine::{ConstantParams, Engine, NodeKind};

fn engine() -> Option<Engine> {
    match adam_render::headless_engine(256) {
        Ok((e, _, device)) => {
            eprintln!("Merge test on {device}");
            Some(e)
        }
        Err(error) => {
            eprintln!("No render device, skipping Merge test ({error})");
            None
        }
    }
}

fn solid(e: &mut Engine, color: [f32; 4]) -> usize {
    let c = ConstantParams { color, width: TILE + 1, height: 1 };
    e.graph.add("Solid", NodeKind::Constant(Box::new(c)), vec![], [0.0; 2])
}

fn over(e: &mut Engine, a: usize, b: Option<usize>, mask: Option<usize>) -> usize {
    e.graph.add("Merge", NodeKind::Merge, vec![Some(a), b, mask], [0.0; 2])
}

fn layered_graphic() {
    let Some(mut e) = engine() else { return };
    let blue = solid(&mut e, [0.0, 0.0, 1.0, 1.0]);
    let red = solid(&mut e, [1.0 / 256.0, 0.0, 0.0, 0.0]);
    let mut image = blue;
    let mut layers = Vec::new();
    for i in 0..192 {
        // Continue through A as well as a long chain through B.
        let (a, b) = if i < 16 { (image, red) } else { (red, image) };
        image = over(&mut e, a, Some(b), None);
        layers.push(image);
        // Plus, in increments exactly representable even in half precision.
        e.graph.get_mut(image).unwrap().params[0] = 1.0;
    }
    let green = solid(&mut e, [0.0, 1.0, 0.0, 1.0]);
    let mask = solid(&mut e, [0.25, 0.0, 0.0, 0.5]);
    let top = over(&mut e, green, Some(image), Some(mask));
    e.graph.rehash(&e.sources);
    let expected = [[0.375, 0.5, 0.5, 1.0]];
    assert_eq!(e.read_pixels(top, "rgba", 0, 0, 1, 1).2, expected);

    // Organising the same drawing into groups introduces input and output routes.
    // Ask for another tile so the first render cannot satisfy this one.
    for section in layers.chunks(24) {
        e.graph.collapse_to_group(section).unwrap();
    }
    e.graph.rehash(&e.sources);
    let x = TILE as i32;
    assert_eq!(e.read_pixels(top, "rgba", x, 0, x + 1, 1).2, expected);
}

#[test]
fn many_merges_on_a_small_stack() {
    // The usual Windows executable reserves 1 MiB. Unoptimised test binaries
    // also need room for larger frames during graphics device setup.
    let stack = if cfg!(debug_assertions) { 4 << 20 } else { 1 << 20 };
    std::thread::Builder::new().stack_size(stack).spawn(layered_graphic).unwrap().join().unwrap();
}

#[test]
fn shared_inputs_custom_mask_and_a_partial_cache_hit() {
    let Some(mut e) = engine() else { return };
    let blue = solid(&mut e, [0.0, 0.0, 1.0, 1.0]);
    // Red stops at the tile boundary. The two output pixels are different.
    let c = ConstantParams { color: [1.0, 0.0, 0.0, 1.0], width: TILE, height: 1 };
    let red = e.graph.add("Red", NodeKind::Constant(Box::new(c)), vec![], [0.0; 2]);
    let mask = solid(&mut e, [0.25, 0.0, 0.0, 0.5]);
    let mask = over(&mut e, mask, None, None);
    // With no B the mask still applies over transparent black.
    let foreground = over(&mut e, red, None, Some(mask));
    e.graph.get_mut(foreground).unwrap().mask_ch.channel = 0;
    let background = over(&mut e, blue, None, Some(mask));
    let top = over(&mut e, foreground, Some(background), None);
    e.graph.rehash(&e.sources);
    let x = TILE as i32;
    let left = [0.25, 0.0, 0.375, 0.625];
    let right = [0.0, 0.0, 0.5, 0.5];
    assert_eq!(e.read_pixels(top, "rgba", x - 1, 0, x, 1).2, [left]);
    // Only the right tile needs work. Its result must land in slot 1.
    assert_eq!(e.read_pixels(top, "rgba", x - 1, 0, x + 1, 1).2, [left, right]);
}
