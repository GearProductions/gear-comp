//! Grain node: it adds its grain to the image and changes nothing else. Dark saturated reds kept
//! their hue only roughly (green and blue came back at 4 of 255 where the image has none, in rings
//! along a smooth gradient): the whole image went through the display tables and back.

use adam_core::TileCoord;
use adam_engine::{DigitalFilmParams, Engine, ExpressionParams, NodeKind, RGBA};

const W: u32 = 128;
const H: u32 = 96;

/// The image under the grain: pure display reds, from black to 0.03 along x (rows below the
/// middle), and neutral greys up to 0.3 (rows above it).
fn engine() -> Option<(Engine, usize)> {
    // OCIO's built-in config, so that the display chain is on without the config of an installation
    let _ = adam_ocio::set_process_config("ocio://default".into());
    assert!(adam_ocio::default_display_view("ocio://default").is_some(), "OCIO's built-in config opens");
    let (mut e, _, _) = adam_render::headless_engine(1000).ok()?;
    e.sources.push(adam_engine::Source::synthetic(W, H));
    let rd = e.graph.add("Read", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
    let program = "t = floor(x) / 127\nred = y < 48\nr = red ? 0.0184 * t : 0.3 * t\ng = red ? 0.0021 * t : 0.3 * t\nb = red ? 0.0006 * t : 0.3 * t\na = 1";
    let img = image(&mut e, rd, program);
    e.exact = true;
    Some((e, img))
}

/// An image made by an expression, the size of node `rd`.
fn image(e: &mut Engine, rd: usize, program: &str) -> usize {
    let params = ExpressionParams { program: program.into(), ..Default::default() };
    let img = e.graph.add("Image", NodeKind::Expression(Box::new(params.clone())), vec![Some(rd), None], [0.0, 100.0]);
    e.graph.rehash(&e.sources);
    e.expr_compile(&params, rd).expect("program");
    img
}

/// The node's pixels at full resolution, RGB.
fn grab(e: &mut Engine, node: usize) -> Vec<[f32; 3]> {
    e.graph.rehash(&e.sources);
    e.begin_frame();
    let refs = e.eval(node, RGBA, 0, &[TileCoord { tx: 0, ty: 0 }]);
    e.end_frame();
    let words = e.read_tiles_half(&refs).remove(0);
    let h = |v: u32| half::f16::from_bits(v as u16).to_f32();
    let row = adam_core::TILE;
    (0..H).flat_map(|y| (0..W).map(move |x| ((y * row + x) * 2) as usize)).map(|i| [h(words[i]), h(words[i] >> 16), h(words[i + 1])]).collect()
}

fn grain(e: &mut Engine, img: usize, intensity: f32, display_mode: bool) -> Vec<[f32; 3]> {
    let mut p = DigitalFilmParams::grain_node();
    p.grain.intensity = intensity;
    p.display_mode = display_mode;
    // 10 micrometres a pixel, as a film frame scanned in 4K
    p.grain.format = "custom".into();
    p.grain.custom_mm = 1.28;
    let n = e.graph.add("Grain", NodeKind::DigitalFilm(Box::new(p)), vec![Some(img)], [0.0, 200.0]);
    grab(e, n)
}

/// No grain: the image itself, to the last bit, through the display chain or not.
#[test]
fn no_grain_leaves_the_image() {
    let Some((mut e, img)) = engine() else { return };
    let base = grab(&mut e, img);
    assert!(base.iter().any(|p| p[0] > 0.01 && p[1] < 0.003), "the image has dark reds");
    for display_mode in [true, false] {
        assert!(grain(&mut e, img, 0.0, display_mode) == base, "display chain {display_mode}");
    }
}

/// On linear values, what is brighter than white keeps its value: a sun broke up into black and
/// saturated dots.
#[test]
fn values_above_white_get_no_grain() {
    let Some((mut e, img)) = engine() else { return };
    let rd = e.graph.get(img).unwrap().inputs[0].unwrap();
    let ramp = image(&mut e, rd, "t = 12 * floor(x) / 127\nr = t\ng = t\nb = t\na = 1");
    let base = grab(&mut e, ramp);
    let out = grain(&mut e, ramp, 1.0, false);
    let (mut bright, mut grained) = (0, 0);
    for (a, b) in base.iter().zip(&out) {
        if a[0] >= 1.0 {
            bright += 1;
            assert_eq!(a, b);
        } else if a != b {
            grained += 1;
        }
    }
    assert!(bright > 10_000 && grained > 300, "{bright} pixels above white, {grained} with grain below");
}

/// With grain: the mean of each band of columns stays the image's (a dark red stays red), the
/// greys do get grain, and no value goes below zero.
#[test]
fn grain_keeps_the_colour_under_it() {
    let Some((mut e, img)) = engine() else { return };
    let base = grab(&mut e, img);
    let out = grain(&mut e, img, 4.5, true);
    assert!(out.iter().flatten().all(|v| *v >= 0.0), "a value below zero");
    let mut worst = 0f32;
    for (rows, name) in [(0..H / 2, "first rows"), (H / 2..H, "last rows")] {
        for x0 in (0..W).step_by(8) {
            let mean = |v: &[[f32; 3]], k: usize| {
                rows.clone().flat_map(|y| (x0..x0 + 8).map(move |x| (y * W + x) as usize)).map(|i| v[i][k] as f64).sum::<f64>() / (8 * H / 2) as f64
            };
            for k in 0..3 {
                let (a, b) = (mean(&base, k), mean(&out, k));
                worst = worst.max((a - b).abs() as f32);
                assert!((a - b).abs() < 2e-4 + 0.01 * a, "{name}, columns from {x0}, channel {k}: {a} became {b}");
            }
        }
    }
    println!("largest difference of the means: {worst}");
    let changed = out.iter().zip(&base).filter(|(a, b)| b[1] > 0.05 && a != b).count();
    assert!(changed > 1000, "the greys got no grain ({changed} pixels changed)");
}
