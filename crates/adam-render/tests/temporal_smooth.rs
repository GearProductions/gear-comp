//! TemporalSmooth in a graph (engine with a graphics card or the processor renderer; skipped
//! without one): the input to the bit at radius 0, less noise and no change of what it shows
//! otherwise, its mask, its mix and its view of the frames used; the frames a sequence does not
//! have left out, at its ends and in a hole; a scene saved and opened again gives the same image.
use adam_engine::kernel::KernelParams;
use adam_engine::{Engine, Graph, NodeKind, TemporalSmoothParams};
use std::path::Path;

const W: u32 = 300;
const H: u32 = 280;

/// A still texture under noise drawn again at every frame, none of it when `noise` is 0.
/// (300 x 280: tiles of 256, so the image is read and written over four of them.)
fn texture(noise: f32, size: (u32, u32)) -> NodeKind {
    generator(
        &format!(
            "let grain = vec3<f32>(random(p, u32(G.frame)), random(p, u32(G.frame) + 1000u), random(p, u32(G.frame) + 2000u)) - 0.5;
    let tone = 0.35 + 0.15 * sin(G.x * 0.21) * cos(G.y * 0.17);
    return vec4<f32>(vec3<f32>(tone, tone * 0.8, tone * 0.5) + {noise:?} * grain, 1.0);"
        ),
        size,
    )
}

fn generator(body: &str, size: (u32, u32)) -> NodeKind {
    let mut kp = KernelParams::with_source(&format!("// @input none\nfn kernel(p: vec2<i32>) -> vec4<f32> {{\n    {body}\n}}\n"));
    (kp.width, kp.height) = size;
    NodeKind::Kernel(Box::new(kp))
}

struct Shot {
    e: Engine,
    noisy: usize,
    clean: usize,
    smooth: usize,
}

fn shot(tp: TemporalSmoothParams) -> Option<Shot> {
    let (mut e, _, _) = adam_render::headless_engine(512).ok()?;
    let noisy = e.graph.add("Noisy", texture(0.08, (W, H)), vec![None], [0.0, 100.0]);
    let clean = e.graph.add("Clean", texture(0.0, (W, H)), vec![None], [100.0, 100.0]);
    let smooth = e.graph.add("TemporalSmooth1", NodeKind::TemporalSmooth(Box::new(tp)), vec![Some(noisy), None], [0.0, 200.0]);
    e.set_frame(20);
    Some(Shot { e, noisy, clean, smooth })
}

impl Shot {
    fn pixels(&mut self, n: usize) -> Vec<f32> {
        let f = self.e.graph.frame;
        let (w, h, px) = self.e.rgba_at(n, f, 0).expect("image");
        assert_eq!((w, h), (W as usize, H as usize));
        px
    }

    fn set(&mut self, tp: TemporalSmoothParams) {
        self.e.graph.get_mut(self.smooth).unwrap().kind = NodeKind::TemporalSmooth(Box::new(tp));
    }
}

/// Root mean square of the difference.
fn rms(a: &[f32], b: &[f32]) -> f64 {
    (a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>() / a.len() as f64).sqrt()
}

#[test]
fn smooths_an_image_and_keeps_its_input_at_radius_0() {
    let Some(mut s) = shot(TemporalSmoothParams { radius: 0, ..Default::default() }) else { return };
    let (noisy, clean, n) = (s.pixels(s.noisy), s.pixels(s.clean), s.smooth);
    assert!(s.pixels(n) == noisy, "radius 0: the input");
    s.set(TemporalSmoothParams { mix: 0.0, ..Default::default() });
    assert!(s.pixels(n) == noisy, "mix 0: the input");
    let tp = TemporalSmoothParams::default();
    s.set(tp.clone());
    let out = s.pixels(n);
    let (before, after) = (rms(&noisy, &clean), rms(&out, &clean));
    println!("noise {before:.4} -> {after:.4} ({:.2} times less)", before / after);
    assert!(after * 2.0 < before, "{before} -> {after}");
    // the timeline is where it was, and the panel knows what was used
    assert_eq!(s.e.graph.frame, 20);
    let (frames, average) = s.e.temporal_smooth_used(n).expect("computed at this frame");
    assert!(frames == 7 && average > 6.0 && average <= 7.0, "{frames} {average}");
    // half the mix: half-way
    s.set(TemporalSmoothParams { mix: 0.5, ..tp.clone() });
    let half = s.pixels(n);
    assert!(half.iter().zip(noisy.iter().zip(&out)).all(|(h, (a, b))| (h - (a + b) / 2.0).abs() < 1e-3));
    // the frames used, in grey: one seventh for a pixel's own frame alone, white for all
    s.set(TemporalSmoothParams { show_frames: true, ..tp.clone() });
    let grey = s.pixels(n);
    assert!(grey.chunks(4).all(|p| p[0] == p[1] && p[1] == p[2] && p[3] == 1.0 && p[0] > 0.142 && p[0] <= 1.0));
    let mean = grey.chunks(4).map(|p| p[0] as f64).sum::<f64>() / (W * H) as f64;
    assert!((mean - average as f64 / 7.0).abs() < 2e-3, "{mean} {average}");
    s.set(TemporalSmoothParams { show_frames: true, tolerance: 0.0, ..tp });
    assert!(s.pixels(n).chunks(4).all(|p| (p[0] - 1.0 / 7.0).abs() < 1e-3));
}

/// The mask limits it: the input to the bit where the mask is 0, the averaged image where it is 1.
#[test]
fn follows_its_mask() {
    let Some(mut s) = shot(TemporalSmoothParams::default()) else { return };
    let (n, noisy) = (s.smooth, s.pixels(s.noisy));
    let out = s.pixels(n);
    // a mask black on the left, white on the right
    let mask = generator("return vec4<f32>(0.0, 0.0, 0.0, select(0.0, 1.0, p.x >= 150));", (W, H));
    let mask = s.e.graph.add("Mask", mask, vec![None], [200.0, 100.0]);
    s.e.graph.get_mut(n).unwrap().inputs[1] = Some(mask);
    for invert in [false, true] {
        s.set(TemporalSmoothParams { mask_invert: invert, ..Default::default() });
        let got = s.pixels(n);
        for (i, p) in got.chunks(4).enumerate() {
            let want = if (i as u32 % W < 150) != invert { &noisy } else { &out };
            assert_eq!(p, &want[i * 4..i * 4 + 4], "pixel {i}, inverted {invert}");
        }
    }
}

/// The frames of a window that do not fit together in video memory (seven of 20 tiles in a pool of
/// 128) are read one after the other: the same image as with room for all of them.
#[test]
fn a_window_larger_than_the_pool() {
    let run = |pool: u64| {
        let (mut e, _, _) = adam_render::headless_engine(pool).ok()?;
        let noisy = e.graph.add("Noisy", texture(0.08, (1200, 900)), vec![None], [0.0, 0.0]);
        let n = e.graph.add("TemporalSmooth1", NodeKind::TemporalSmooth(Box::default()), vec![Some(noisy), None], [0.0, 100.0]);
        e.set_frame(20);
        let image = e.rgba_at(n, 20, 0).expect("enough video memory").2;
        assert_eq!(e.temporal_smooth_used(n).map(|u| u.0), Some(7));
        Some(image)
    };
    let Some(small) = run(64) else { return };
    assert!(Some(small) == run(512));
}

/// Saved and opened again: the same image, to the bit.
#[test]
fn a_scene_opened_again_gives_the_same_image() {
    let tp = TemporalSmoothParams { radius: 2, tolerance: 0.05, softness: 2.0, ..Default::default() };
    let Some(mut s) = shot(tp) else { return };
    let before = s.pixels(s.smooth);
    let text = s.e.graph.to_ron_string();
    let (mut e, _, _) = adam_render::headless_engine(512).unwrap();
    e.graph = Graph::from_ron_str(&text).unwrap();
    e.set_frame(20);
    let mut again = Shot { e, ..s };
    let n = again.smooth;
    assert!(again.pixels(n) == before);
}

fn png(path: &Path, v: u8) {
    let mut buf = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut buf, 16, 8);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut w = enc.write_header().unwrap();
        w.write_image_data(&[v; 16 * 8 * 3]).unwrap();
    }
    std::fs::write(path, &buf).unwrap();
}

/// A sequence from 1001 to 1010 whose frame 1006 is missing: at each frame, the frames it has
/// around it and no other (a held first, last or neighbouring frame would count twice), and
/// nothing said to be missing on account of the ones looked for.
#[test]
fn frames_a_sequence_does_not_have_are_left_out() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = std::env::temp_dir().join(format!("adam_tsmooth_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // 10 more at every frame: an average says which frames it was made from
    let value = |f: i32| (f - 1000) as u8 * 10;
    for f in (1001..=1010).filter(|f| *f != 1006) {
        png(&dir.join(format!("plate.{f}.png")), value(f));
    }
    let path = format!("{}/plate.####.png", dir.to_string_lossy().replace('\\', "/"));
    let rd = e.graph.add("Read1", NodeKind::read(0, path), vec![], [0.0, 0.0]);
    e.resolve_reads();
    let tp = TemporalSmoothParams { tolerance: 1e6, follow_motion: false, ..Default::default() };
    let n = e.graph.add("TemporalSmooth1", NodeKind::TemporalSmooth(Box::new(tp)), vec![Some(rd), None], [0.0, 100.0]);
    let red = |e: &mut Engine, n: usize, f: i32| {
        e.set_frame(f);
        e.rgba_at(n, f, 0).expect("image").2[0]
    };
    for (f, of) in [
        (1001, vec![1001, 1002, 1003, 1004]),
        (1002, vec![1001, 1002, 1003, 1004, 1005]),
        (1004, vec![1001, 1002, 1003, 1004, 1005, 1007]),
        (1009, vec![1007, 1008, 1009, 1010]),
        (1010, vec![1007, 1008, 1009, 1010]),
    ] {
        e.forget_missing_frames();
        let got = red(&mut e, n, f);
        assert_eq!(e.temporal_smooth_used(n).map(|u| u.0), Some(of.len()), "frame {f}");
        assert!(e.missing_inputs(n).is_empty(), "frame {f}: {:?}", e.missing_inputs(n));
        // averaged on square roots
        let mean = of.iter().map(|&g| red(&mut e, rd, g).sqrt()).sum::<f32>() / of.len() as f32;
        assert!((got - mean * mean).abs() < 2e-3 * (1.0 + got), "frame {f}: {got} for {}", mean * mean);
    }
    // on both sides of the range it shows what its input does
    for f in [990, 1020] {
        assert_eq!(red(&mut e, n, f), red(&mut e, rd, f), "frame {f}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
