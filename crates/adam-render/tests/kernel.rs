//! Kernel node on the graphics card (skipped without one): user WGSL against the built-in nodes
//! and CPU references, at full resolution and at a proxy level; inputs A to D, the mask, the
//! settings, the frame; a failing kernel; the kernel_test and kernel_check tools.

use adam_core::{level_size, tile_grid, TileCoord, TILE};
use adam_engine::kernel::{from_expression, KernelParams};
use adam_engine::vectorblur::vb_raw;
use adam_engine::{Engine, ExpressionParams, NodeKind, Source, RGBA};
use serde_json::json;

/// A 256 MB pool, as the other GPU tests: the macOS runner's virtual GPU leaves a pool buffer of
/// 1000 MB or more empty without an error (its limits say 4 GB), and every image read back black.
fn engine() -> Option<Engine> {
    adam_render::headless_engine(256).ok().map(|(e, _, _)| e)
}

/// A node's rgba at `level`: (width, height, pixels row by row from the top).
fn grab(e: &mut Engine, node: usize, level: u32) -> (usize, usize, Vec<[f32; 4]>) {
    e.graph.rehash(&e.sources);
    let (w, h) = e.graph.size(node, &e.sources);
    let (lw, lh) = level_size(w, h, level);
    let (gx, gy) = tile_grid(lw, lh);
    let ts: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    let t = TILE as usize;
    e.begin_frame();
    let refs = e.eval(node, RGBA, level, &ts);
    e.end_frame();
    let mut img = vec![[0f32; 4]; (lw * lh) as usize];
    for (tc, words) in ts.iter().zip(e.read_tiles_half(&refs)) {
        if words.is_empty() {
            continue;
        }
        let (x0, y0) = (tc.tx as usize * t, tc.ty as usize * t);
        for py in 0..(lh as usize - y0).min(t) {
            for px in 0..(lw as usize - x0).min(t) {
                img[(y0 + py) * lw as usize + x0 + px] = vb_raw(false, &words, None, py * t + px);
            }
        }
    }
    (lw as usize, lh as usize, img)
}

fn half(v: f32) -> f32 {
    half::f16::from_f32(v).to_f32()
}

/// Largest difference, relative above 1.
fn worst(a: &[[f32; 4]], b: &[[f32; 4]]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).flat_map(|(x, y)| (0..4).map(move |c| (x[c] - y[c]).abs() / y[c].abs().max(1.0))).fold(0.0, f32::max)
}

fn kernel(e: &mut Engine, src: &str, inputs: Vec<Option<usize>>) -> usize {
    e.graph.add("Kernel", NodeKind::Kernel(Box::new(KernelParams::with_source(src))), inputs, [0.0, 0.0])
}

fn generator(e: &mut Engine, src: &str, w: u32, h: u32) -> usize {
    let mut kp = KernelParams::with_source(src);
    (kp.width, kp.height) = (w, h);
    e.graph.add("Gen", NodeKind::Kernel(Box::new(kp)), vec![None], [0.0, 0.0])
}

fn read(e: &mut Engine, w: u32, h: u32) -> usize {
    e.sources.push(Source::synthetic(w, h));
    let s = e.sources.len() - 1;
    e.graph.add("Read", NodeKind::read(s, String::new()), vec![], [0.0, 0.0])
}

const INVERT: &str = "// @input A\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    let c = A(p);\n    return vec4<f32>(1.0 - c.rgb, c.a);\n}\n";
const BOX3: &str = "// @input A\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    var acc = vec4<f32>(0.0);\n    for (var dy = -1; dy <= 1; dy++) {\n        for (var dx = -1; dx <= 1; dx++) {\n            acc += A(p + vec2<i32>(dx, dy));\n        }\n    }\n    return acc / 9.0;\n}\n";

/// A kernel inverting rgb gives the Invert node's image, bit for bit, at level 0 and 1.
#[test]
fn invert_matches_the_invert_node() {
    let Some(mut e) = engine() else { return };
    let rd = read(&mut e, 700, 500);
    let inv = e.graph.add("Invert", NodeKind::Invert(Box::default()), vec![Some(rd), None], [0.0, 0.0]);
    let k = kernel(&mut e, INVERT, vec![Some(rd), None]);
    for level in [0, 1] {
        let (_, _, want) = grab(&mut e, inv, level);
        let (_, _, got) = grab(&mut e, k, level);
        assert!(worst(&got, &want) <= 1e-6, "level {level}: {}", worst(&got, &want));
    }
    assert!(e.frame_errors.is_empty(), "{:?}", e.frame_errors);
}

/// A 3×3 box blur kernel against a CPU box blur of the input it reads, edges clamped, across
/// tile borders, at level 0 and at the proxy level 1.
#[test]
fn box_blur_matches_a_cpu_reference() {
    let Some(mut e) = engine() else { return };
    let rd = read(&mut e, 700, 500);
    let k = kernel(&mut e, BOX3, vec![Some(rd), None]);
    for level in [0, 1] {
        let (w, h, src) = grab(&mut e, rd, level);
        let (w2, h2, got) = grab(&mut e, k, level);
        assert_eq!((w, h), (w2, h2));
        let mut want = vec![[0f32; 4]; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut acc = [0f32; 4];
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let sx = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
                        let sy = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                        for c in 0..4 {
                            acc[c] += src[sy * w + sx][c];
                        }
                    }
                }
                want[y * w + x] = acc.map(|v| half(v / 9.0));
            }
        }
        assert!(worst(&got, &want) <= 2e-3, "level {level}: {}", worst(&got, &want));
    }
}

#[test]
fn bilinear_rgba_across_tile_and_image_edges() {
    // All four channels, including negative values and varying alpha. A quarter
    // pixel plus a three-quarter pixel keeps the reference exactly representable.
    let Some(mut e) = engine() else { return };
    let src = generator(
        &mut e,
        "// @input none
fn kernel(p: vec2i) -> vec4f {
    return vec4f(f32(p.x % 17) - 8., f32(p.y % 23), f32((p.x + 2 * p.y) % 31), f32((p.y + p.x) % 9) * .125);
}",
        TILE * 2 + 13,
        TILE + 7,
    );
    let k = kernel(&mut e, "// @input A\nfn kernel(p: vec2i) -> vec4f { return sample_A(vec2f(p) + vec2f(1.25, 0.75)); }", vec![Some(src), None]);
    for level in [0, 1] {
        let (w, h, reference) = grab(&mut e, src, level);
        let (w2, h2, got) = grab(&mut e, k, level);
        assert_eq!((w, h), (w2, h2));
        assert!(reference.iter().any(|c| c[0] < 0.0 && c[3] > 0.0));
        for y in 0..h {
            for x in 0..w {
                // Kernel coordinates count upwards. Readback starts at the top.
                let at = |i: usize, j: usize| reference[j * w + i.min(w - 1)];
                let mix = |row, c: usize| 0.25 * at(x, row)[c] + 0.75 * at(x + 1, row)[c];
                let want: [f32; 4] = std::array::from_fn(|c| 0.75 * mix(y, c) + 0.25 * mix(y.saturating_sub(1), c));
                assert_eq!(got[y * w + x], want, "level {level}, ({x},{y})");
            }
        }
    }
}

#[test]
fn reached_blurs_match_whole_tiles_with_bounded_submissions() {
    let Some(mut e) = engine() else { return };
    let mut top = generator(
        &mut e,
        "// @input none\nfn kernel(p: vec2<i32>) -> vec4<f32> { return vec4<f32>(f32(p.x % 17), f32(p.y % 23), 0., 1.); }",
        4096,
        3072,
    );
    for _ in 0..4 {
        top = kernel(&mut e, &format!("// @reach 1\n{BOX3}"), vec![Some(top), None]);
    }
    let read = |e: &mut Engine, n, t| {
        e.begin_frame();
        let r = e.eval(n, RGBA, 0, &[t]);
        e.end_frame();
        assert!(e.frame_errors.is_empty() && e.stats.out_of_memory == 0);
        assert_ne!(r[0][0], adam_engine::NONE);
        (e.read_tile(r[0]), e.stats.jobs)
    };
    let centre = TileCoord { tx: 7, ty: 5 };
    let edge = TileCoord { tx: 8, ty: 5 };
    e.submit_budget = Some(3);
    let (a, jobs) = read(&mut e, top, centre);
    assert_eq!(e.submit_max_jobs, 3);
    assert!(e.submits > 1);
    let (b, _) = read(&mut e, top, edge);
    e.clear_cache();
    e.whole_tiles = true;
    e.submit_budget = None;
    let (full, whole_jobs) = read(&mut e, top, centre);
    assert!(jobs < whole_jobs, "{jobs} versus {whole_jobs}");
    assert!(a == full);
    assert!(b == read(&mut e, top, edge).0);
}

#[test]
fn panning_reuses_the_tiles_around_glow() {
    use adam_engine::{LayerBlendParams, PhotoAdjustParams};

    let Some(mut e) = engine() else { return };
    let src = generator(
        &mut e,
        "// @input none
fn kernel(p: vec2<i32>) -> vec4<f32> {
    return vec4<f32>(f32(p.x % 251) / 90., f32(p.y % 191) / 191., f32((p.x + p.y) % 173) / 173., 1.);
}",
        8 * TILE,
        3 * TILE,
    );
    let mut own = src;
    for _ in 0..4 {
        own = kernel(&mut e, INVERT, vec![Some(own), None]);
    }
    let adjust = |e: &mut Engine, i, exposure| {
        let p = PhotoAdjustParams { exposure, ..Default::default() };
        e.graph.add("Adjust", NodeKind::PhotoAdjust(Box::new(p)), vec![Some(i), None], [0.; 2])
    };
    let first = adjust(&mut e, src, 0.3);
    let second = adjust(&mut e, first, -0.2);
    let blend = LayerBlendParams { opacity: 0.6, ..Default::default() };
    let mix = e.graph.add("Blend", NodeKind::LayerBlend(Box::new(blend)), vec![Some(second), Some(first), None, None], [0.; 2]);
    let glow = |e: &mut Engine, i| e.graph.add("Glow", NodeKind::Glow(Box::default()), vec![Some(i), None], [0.; 2]);
    let a = glow(&mut e, own);
    let g = glow(&mut e, mix);
    let c = e.graph.add("Bokeh", NodeKind::Bokeh(Box::default()), vec![Some(g), None, None], [0.; 2]);

    let pan = |e: &mut Engine, n, whole| {
        e.clear_cache();
        e.whole_tiles = whole;
        let mut jobs = 0;
        let mut pixels = Vec::new();
        for x in 1..=4 {
            let tiles = [x, x + 1].map(|tx| TileCoord { tx, ty: 1 });
            e.begin_frame();
            let refs = e.eval(n, RGBA, 0, &tiles);
            e.end_frame();
            assert!(e.frame_errors.is_empty() && e.stats.out_of_memory == 0);
            assert!(refs.iter().all(|r| r[0] != adam_engine::NONE));
            jobs += e.stats.jobs;
            pixels.extend(e.read_tiles_half(&refs));
        }
        assert!(pixels.iter().all(|p| p.iter().any(|&v| v != 0)));
        assert!(e.gpu_errors().is_empty());
        (jobs, pixels)
    };
    for n in [a, c] {
        let (whole, expected) = pan(&mut e, n, true);
        let (jobs, actual) = pan(&mut e, n, false);
        assert!(actual == expected, "node {n}");
        assert!(jobs * 100 <= whole * 103, "node {n}: {jobs} jobs versus {whole} whole");
    }
}

#[test]
fn reached_tiles_are_reused_when_the_request_covers_the_image() {
    let Some(mut e) = engine() else { return };
    e.exact = true;
    let source = |e: &mut Engine, w, h| {
        generator(
            e,
            "// @input none
fn kernel(p: vec2<i32>) -> vec4<f32> {
    return vec4<f32>(f32(p.x % 251) / 251., f32(p.y % 191) / 191., f32((p.x + p.y) % 173) / 173., 1.);
}",
            w,
            h,
        )
    };
    let blur = |e: &mut Engine, mut n, count| {
        for i in 0..count {
            let step = if i % 2 == 0 { "3, 0" } else { "0, 3" };
            let src = format!(
                "// @reach 3
fn kernel(p: vec2<i32>) -> vec4<f32> {{
    let d = vec2<i32>({step});
    return (A(p - d) + A(p) * 2. + A(p + d)) * 0.25;
}}"
            );
            n = kernel(e, &src, vec![Some(n), None]);
        }
        n
    };
    let render = |e: &mut Engine, n, tiles: &[TileCoord]| {
        e.begin_frame();
        let refs = e.eval(n, RGBA, 0, tiles);
        e.end_frame();
        assert!(e.frame_errors.is_empty() && e.stats.out_of_memory == 0);
        assert!(refs.iter().all(|r| r[0] != adam_engine::NONE));
        let pixels = e.read_tiles_half(&refs);
        assert!(pixels.iter().all(|p| p.iter().any(|&v| v != 0)));
        assert!(e.gpu_errors().is_empty());
        (pixels, e.stats.jobs)
    };

    let src = source(&mut e, 539, 317);
    let three = blur(&mut e, src, 3);
    let glow = e.graph.add("Glow", NodeKind::Glow(Box::default()), vec![Some(three), None], [0.; 2]);
    let bokeh = e.graph.add("Bokeh", NodeKind::Bokeh(Box::default()), vec![Some(glow), None, None], [0.; 2]);
    let (gx, gy) = tile_grid(539, 317);
    let all: Vec<_> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    render(&mut e, src, &all);
    let (centre, jobs) = render(&mut e, bokeh, &all[1..2]);
    assert_eq!(jobs, 80);
    let (cached, jobs) = render(&mut e, glow, &all);
    assert_eq!(jobs, 0);

    let big = source(&mut e, 8192, 5464);
    let six = blur(&mut e, big, 6);
    let tile = [TileCoord { tx: 14, ty: 10 }];
    let (small, jobs) = render(&mut e, six, &tile);
    assert_eq!(jobs, 55);

    let two = blur(&mut e, big, 2);
    let mix = kernel(
        &mut e,
        "// @input A, B
// @reach 3
fn kernel(p: vec2<i32>) -> vec4<f32> {
    let d = vec2<i32>(3, 0);
    return (A(p - d) + B(p) * 2. + A(p + d)) * 0.25;
}",
        vec![Some(two), Some(big), None],
    );
    e.clear_cache();
    let (shared, jobs) = render(&mut e, mix, &tile);
    assert_eq!(jobs, 28);

    e.clear_cache();
    e.whole_tiles = true;
    assert!(centre == render(&mut e, bokeh, &all[1..2]).0);
    assert!(cached == render(&mut e, glow, &all).0);
    e.clear_cache();
    assert!(shared == render(&mut e, mix, &tile).0);
    e.clear_cache();
    assert!(small == render(&mut e, six, &tile).0);
}

/// Two inputs, a setting from `values` and the mask: right of the middle |A − B| × gain, left
/// of it A unchanged (the mask's alpha is 0 there).
#[test]
fn two_inputs_values_and_mask() {
    let Some(mut e) = engine() else { return };
    let rd = read(&mut e, 600, 300);
    let inv = e.graph.add("Invert", NodeKind::Invert(Box::default()), vec![Some(rd), None], [0.0, 0.0]);
    let mask = generator(
        &mut e,
        "// @input none\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return vec4<f32>(0.0, 0.0, 0.0, select(0.0, 1.0, G.u > 0.5));\n}\n",
        600,
        300,
    );
    let src = "// @input A, B\n// @param gain: f32 = 1 [0, 4]\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return vec4<f32>(abs(A(p).rgb - B(p).rgb) * P.gain, A(p).a);\n}\n";
    let mut kp = KernelParams::with_source(src);
    kp.values.insert("gain".into(), vec![0.5]);
    let k = e.graph.add("K", NodeKind::Kernel(Box::new(kp)), vec![Some(rd), Some(inv), Some(mask)], [0.0, 0.0]);
    let (w, h, a) = grab(&mut e, rd, 0);
    let (_, _, b) = grab(&mut e, inv, 0);
    let (_, _, got) = grab(&mut e, k, 0);
    let mut want = vec![[0f32; 4]; w * h];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            want[i] = a[i];
            if (x as f32 + 0.5) / w as f32 > 0.5 {
                for c in 0..3 {
                    want[i][c] = half((a[i][c] - b[i][c]).abs() * 0.5);
                }
            }
        }
    }
    assert!(worst(&got, &want) <= 2e-3, "{}", worst(&got, &want));
    // the mix: half of the way
    if let Some(NodeKind::Kernel(kp)) = e.graph.get_mut(k).map(|n| &mut n.kind) {
        kp.mix = 0.5;
    }
    let (_, _, mixed) = grab(&mut e, k, 0);
    let i = 150 * w + 500;
    for c in 0..3 {
        let m = a[i][c] + (want[i][c] - a[i][c]) * 0.5;
        assert!((mixed[i][c] - m).abs() <= 2e-3 * m.abs().max(1.0), "{c}: {} vs {m}", mixed[i][c]);
    }
}

/// Inputs C and D (their neighbourhoods in aux), a read 256 pixels away (the guaranteed reach) across tile borders.
#[test]
fn inputs_c_and_d() {
    let Some(mut e) = engine() else { return };
    let (w, h) = (700u32, 300u32);
    let solid = |e: &mut Engine, v: f32| {
        generator(e, &format!("// @input none\nfn kernel(p: vec2<i32>) -> vec4<f32> {{\n    return vec4<f32>({v:?});\n}}\n"), w, h)
    };
    let a = solid(&mut e, 0.01);
    let b = solid(&mut e, 0.02);
    let c = generator(
        &mut e,
        "// @input none\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return vec4<f32>(f32(p.x) / 1000.0, f32(p.y) / 1000.0, 0.0, 1.0);\n}\n",
        w,
        h,
    );
    let d = solid(&mut e, 0.025);
    let k = kernel(&mut e, "// @input A, B, C, D\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return A(p) + B(p) * 2.0 + C(p + vec2<i32>(256, 0)) * 4.0 + D(p) * 8.0;\n}\n", vec![Some(a), Some(b), Some(c), Some(d), None]);
    let (lw, lh, got) = grab(&mut e, k, 0);
    assert_eq!((lw, lh), (w as usize, h as usize));
    for y in [0usize, 100, 299] {
        for x in [0usize, 10, 255, 256, 300, 399, 400, 512, 699] {
            let g = got[y * lw + x];
            let cx = (x + 256).min(w as usize - 1) as f32 / 1000.0;
            let cy = (h as usize - 1 - y) as f32 / 1000.0;
            let want_r = 0.05 + 4.0 * cx + 0.2;
            let want_g = 0.05 + 4.0 * cy + 0.2;
            // half-float tiles: C at 0.5 and the result at 2.3 are each one half step off at most
            let tol = |v: f32| 3e-3 * v.abs().max(1.0);
            assert!((g[0] - want_r).abs() < tol(want_r) && (g[1] - want_g).abs() < tol(want_g), "({x}, {y}): {g:?} vs {want_r} {want_g}");
        }
    }
}

/// Globals at a proxy level: G.x G.y in full-resolution pixels from the bottom left, G.scale,
/// G.level, p from the bottom.
#[test]
fn globals_at_a_proxy_level() {
    let Some(mut e) = engine() else { return };
    let k = generator(
        &mut e,
        "// @input none\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return vec4<f32>(G.x, G.y, G.scale * 10.0 + f32(G.level), f32(p.y));\n}\n",
        512,
        256,
    );
    let (w, h, got) = grab(&mut e, k, 1);
    assert_eq!((w, h), (256, 128));
    assert_eq!(got[3], [7.0, 255.0, 21.0, 127.0]);
    assert_eq!(got[(h - 1) * w], [1.0, 1.0, 21.0, 0.0]);
}

/// A kernel reading G.frame changes with the frame (hash and pixels), whatever the spelling (a
/// copy of G, a space before the dot); one that does not, does not.
#[test]
fn frame_use_changes_the_hash() {
    let Some(mut e) = engine() else { return };
    let k = generator(&mut e, "// @input none\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return vec4<f32>(G.frame);\n}\n", 64, 64);
    let copy = generator(&mut e, "// @input none\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    let g = G;\n    return vec4<f32>(g.frame);\n}\n", 64, 64);
    let spaced = generator(&mut e, "// @input none\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return vec4<f32>(G .frame);\n}\n", 64, 64);
    let still = generator(&mut e, "// @input none\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    let g = G;\n    return vec4<f32>(g.u);\n}\n", 64, 64);
    let mut seen = Vec::new();
    for f in [5, 9] {
        e.set_frame(f);
        for n in [k, copy, spaced] {
            let (_, _, px) = grab(&mut e, n, 0);
            assert_eq!(px[0][0], f as f32);
        }
        let h = |id: usize| e.graph.get(id).unwrap().hash;
        seen.push([h(k), h(copy), h(spaced), h(still)]);
    }
    for n in 0..3 {
        assert_ne!(seen[0][n], seen[1][n], "kernel {n}");
    }
    assert_eq!(seen[0][3], seen[1][3]);
}

/// A kernel that does not compile passes A through and says why (frame errors, kernel_errors);
/// so does one wgpu refuses at pipeline creation (naga accepts it: an override with no value).
#[test]
fn failing_kernels_pass_a_through() {
    let Some(mut e) = engine() else { return };
    let rd = read(&mut e, 300, 200);
    let bad = kernel(&mut e, "// @input A\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return A(p) * nope;\n}\n", vec![Some(rd), None]);
    let (_, _, a) = grab(&mut e, rd, 0);
    let (_, _, got) = grab(&mut e, bad, 0);
    assert_eq!(worst(&got, &a), 0.0);
    assert!(e.frame_errors.iter().any(|(n, m)| *n == bad && m.contains("nope")), "{:?}", e.frame_errors);
    let NodeKind::Kernel(kp) = e.graph.get(bad).unwrap().kind.clone() else { panic!() };
    let errs = e.kernel_errors(&kp);
    assert_eq!((errs[0].line, errs[0].col), (3, 19), "{errs:?}");
    assert!(!e.kernel_errors_upstream(bad).is_empty());
    // the driver's refusal
    let big = kernel(
        &mut e,
        "// @input A\noverride gain: f32;\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return A(p) * gain;\n}\n",
        vec![Some(rd), None],
    );
    let NodeKind::Kernel(kp) = e.graph.get(big).unwrap().kind.clone() else { panic!() };
    assert!(adam_engine::kernel::check(&kp.source).is_ok());
    let (_, _, got) = grab(&mut e, big, 0);
    assert_eq!(worst(&got, &a), 0.0);
    let errs = e.kernel_errors(&kp);
    assert!(errs.len() == 1 && errs[0].line == 0 && errs[0].message.starts_with("graphics driver"), "{errs:?}");
    // fixed: the image is computed, the errors go
    if let Some(n) = e.graph.get_mut(bad) {
        if let NodeKind::Kernel(kp) = &mut n.kind {
            kp.source = INVERT.into();
        }
    }
    let (_, _, _) = grab(&mut e, bad, 0);
    assert!(!e.frame_errors.iter().any(|(n, _)| *n == bad));
}

/// An Expression program converted to a Kernel gives the Expression node's image.
#[test]
fn expression_converted_to_a_kernel() {
    let Some(mut e) = engine() else { return };
    let rd = read(&mut e, 400, 300);
    e.set_frame(7);
    let program = "t = r * 2 - g / 3 + b % 0.3\nr = t > 0.5 ? sqrt(abs(t)) : -t; g = min(r, g, b) + max(x / width, v)\nb = mix(r, b, u) + smoothstep(0.2, 0.8, b) + luma(r, g, b) + mod(frame, 3) + round(b * 4) + clamp(a * 3, 0, 1)";
    for unpremult in [false, true] {
        let ep = ExpressionParams { program: program.into(), unpremult, ..Default::default() };
        let ex = e.graph.add("Expr", NodeKind::Expression(Box::new(ep)), vec![Some(rd), None], [0.0, 0.0]);
        let k = kernel(&mut e, &from_expression(program, unpremult).unwrap(), vec![Some(rd), None]);
        let (_, _, want) = grab(&mut e, ex, 0);
        let (_, _, got) = grab(&mut e, k, 0);
        assert!(worst(&got, &want) <= 2e-3, "unpremult {unpremult}: {}", worst(&got, &want));
    }
}

/// kernel_check and kernel_test: answers without touching the scene; test images, scene nodes,
/// a comparison, the driver's and naga's errors.
#[test]
fn kernel_tools() {
    let Some(mut e) = engine() else { return };
    let cat: adam_engine::agent::Catalog = Vec::new();
    let call = |e: &mut Engine, name: &str, a: serde_json::Value| adam_engine::agent::call(e, &cat, name, &a);
    let r = call(
        &mut e,
        "kernel_check",
        json!({"source": "// @input A, B\n// @param k: vec3 = (1, 2, 3)\nfn kernel(p: vec2<i32>) -> vec4<f32> { return A(p) * G.frame; }"}),
    )
    .unwrap();
    assert_eq!(r["ok"], true);
    assert_eq!(r["inputs"], json!(["A", "B"]));
    assert_eq!(r["params"][0]["default"], json!([1.0, 2.0, 3.0]));
    assert_eq!(r["uses_frame"], true);
    let r = call(&mut e, "kernel_check", json!({"source": "fn kernel(p: vec2<i32>) -> vec4<f32> {\n  return vec4<f32>(x);\n}"})).unwrap();
    assert_eq!((r["ok"].clone(), r["errors"][0]["line"].clone(), r["errors"][0]["col"].clone()), (json!(false), json!(2), json!(20)), "{r}");
    // a scene: Read → Invert
    let rd = read(&mut e, 640, 360);
    let inv = e.graph.add("Invert", NodeKind::Invert(Box::default()), vec![Some(rd), None], [0.0, 0.0]);
    let before = serde_json::to_value(&e.graph).unwrap();
    // on the default ramp: invert of (u, v, 1 − u)
    let r = call(&mut e, "kernel_test", json!({"source": INVERT})).unwrap();
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["size"], json!([256, 256]));
    assert!((r["stats"]["r"]["mean"].as_f64().unwrap() - 0.5).abs() < 0.01, "{r}");
    assert_eq!(r["stats"]["nan_count_rgba"], json!([0, 0, 0, 0]));
    // on a scene node, compared with the Invert node: the same
    let r = call(&mut e, "kernel_test", json!({"source": INVERT, "inputs": [rd], "compare": inv})).unwrap();
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["size"], json!([640, 360]));
    assert!(r["compare"]["max_abs_difference_rgba"].as_array().unwrap().iter().all(|v| v.as_f64().unwrap() < 1e-6), "{r}");
    // settings and test images
    let src =
        "// @input A, B\n// @param k: f32 = 1\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return vec4<f32>(A(p).r * P.k, B(p).g, B(p).b, 1.0);\n}\n";
    let r =
        call(&mut e, "kernel_test", json!({"source": src, "values": {"k": 2}, "inputs": ["solid:0.25,0,0,1", "solid:0,0.5,0,1"], "size": [64, 32]}))
            .unwrap();
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(r["size"], json!([64, 32]));
    assert!((r["stats"]["r"]["mean"].as_f64().unwrap() - 0.5).abs() < 1e-3, "{r}");
    assert!((r["stats"]["g"]["mean"].as_f64().unwrap() - 0.5).abs() < 1e-3, "{r}");
    assert_eq!(r["stats"]["inf_count_rgba"], json!([0, 0, 0, 0]));
    // mistakes: naga's, the driver's, arguments
    let r = call(&mut e, "kernel_test", json!({"source": "fn kernel(p: vec2<i32>) -> vec4<f32> { return 1; }"})).unwrap();
    assert_eq!((r["ok"].clone(), r["stage"].clone()), (json!(false), json!("check")));
    let r = call(
        &mut e,
        "kernel_test",
        json!({"source": "// @input A\noverride gain: f32;\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return A(p) * gain;\n}\n"}),
    )
    .unwrap();
    assert_eq!((r["ok"].clone(), r["stage"].clone()), (json!(false), json!("gpu")), "{r}");
    assert!(call(&mut e, "kernel_test", json!({"source": INVERT, "values": {"nope": 1}})).unwrap_err().contains("no parameter"));
    assert!(call(&mut e, "kernel_test", json!({"source": INVERT, "inputs": ["ramp", "noise"]})).unwrap_err().contains("1 image input"));
    assert!(call(&mut e, "kernel_test", json!({"source": INVERT, "inputs": ["plaid"]})).unwrap_err().contains("unknown test input"));
    // the scene is as it was
    assert_eq!(serde_json::to_value(&e.graph).unwrap(), before);
    // node_details: the reference and the errors
    let k = kernel(&mut e, "// @input A\nfn kernel(p: vec2<i32>) -> vec4<f32> { return A(p) * nope; }", vec![Some(rd), None]);
    let d = call(&mut e, "node_details", json!({"id": k})).unwrap();
    assert!(d["help"]["language"].as_str().unwrap().contains("fn kernel(p: vec2<i32>) -> vec4<f32>"));
    assert_eq!(d["errors"][0]["line"], json!(2));
    // set_params on the source: inputs and settings follow
    call(&mut e, "set_params", json!({"id": k, "changes": [{"path": "/kind/Kernel/source", "value": "// @input A, B\n// @param amount: f32 = 0.3\nfn kernel(p: vec2<i32>) -> vec4<f32> { return mix(A(p), B(p), P.amount); }"}]})).unwrap();
    let d = call(&mut e, "node_details", json!({"id": k})).unwrap();
    assert_eq!(d["inputs"].as_array().unwrap().len(), 3);
    assert_eq!(d["value"]["kind"]["Kernel"]["values"]["amount"], json!([0.30000001192092896]));
    assert_eq!(d["errors"], json!([]));
    call(&mut e, "set_params", json!({"id": k, "changes": [{"path": "/kind/Kernel/values/amount", "value": 0.75}]})).unwrap();
    // uses_frame: the same in kernel_check and node_details (from the compiled module)
    let copy = "// @input A\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    let g = G;\n    return A(p) * g.u;\n}";
    assert_eq!(call(&mut e, "kernel_check", json!({"source": copy})).unwrap()["uses_frame"], false);
    call(&mut e, "set_params", json!({"id": k, "changes": [{"path": "/kind/Kernel/source", "value": copy}]})).unwrap();
    assert_eq!(call(&mut e, "node_details", json!({"id": k})).unwrap()["help"]["declared"]["uses_frame"], false);
    let framed = copy.replace("g.u", "g.frame");
    assert_eq!(call(&mut e, "kernel_check", json!({"source": framed})).unwrap()["uses_frame"], true);
    call(&mut e, "set_params", json!({"id": k, "changes": [{"path": "/kind/Kernel/source", "value": framed}]})).unwrap();
    assert_eq!(call(&mut e, "node_details", json!({"id": k})).unwrap()["help"]["declared"]["uses_frame"], true);
    // the linked file is the user's: an agent cannot set it, by any path; nothing changes
    let before = serde_json::to_value(e.graph.get(k).unwrap()).unwrap();
    let mut whole = before["kind"]["Kernel"].clone();
    whole["file"] = json!("C:/Users/me/AppData/Local/GearComp/assistant.json");
    for change in [
        json!({"path": "/kind/Kernel/file", "value": "D:/k/blur.wgsl"}),
        json!({"path": "/kind/Kernel", "value": whole}),
        json!({"path": "/kind", "value": {"Kernel": whole}}),
    ] {
        let err = call(&mut e, "set_params", json!({"id": k, "changes": [change]})).unwrap_err();
        assert!(err.contains("chosen by the user") || err.contains("path not found"), "{err}");
    }
    let err = call(&mut e, "set_params", json!({"id": k, "changes": [{"path": "/kind/Kernel", "value": whole}]})).unwrap_err();
    assert!(err.contains("Link to a file"), "{err}");
    assert_eq!(serde_json::to_value(e.graph.get(k).unwrap()).unwrap(), before);
    // nor through batch, nor by turning another node into a linked Kernel
    let r = call(&mut e, "batch", json!({"calls": [{"tool": "set_params", "args": {"id": k, "changes": [{"path": "/kind/Kernel", "value": whole}]}}]})).unwrap();
    assert!(r["results"][0]["error"].as_str().unwrap().contains("chosen by the user"), "{r}");
    let err = call(&mut e, "set_params", json!({"id": inv, "changes": [{"path": "/kind", "value": {"Kernel": whole}}]})).unwrap_err();
    assert!(err.contains("chosen by the user"), "{err}");
    assert!(matches!(e.graph.get(inv).unwrap().kind, NodeKind::Invert(_)));
}

/// Time of a 4K frame: a 7×7 kernel, a copy kernel and the Invert node (kernels dispatched in
/// chunks of KERNEL_CHUNK tiles, one submission each). Measurement only: cargo test -- --ignored.
#[test]
#[ignore]
fn kernel_chunk_timing() {
    let Some(mut e) = engine() else { return };
    let rd = read(&mut e, 3840, 2160);
    let src = "// @input A\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    var acc = vec4<f32>(0.0);\n    for (var dy = -3; dy <= 3; dy++) {\n        for (var dx = -3; dx <= 3; dx++) {\n            acc += A(p + vec2<i32>(dx, dy));\n        }\n    }\n    return acc / 49.0;\n}\n";
    let _ = grab(&mut e, rd, 0);
    let copy = "// @input A\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return A(p);\n}\n";
    for round in 0..4 {
        let src = if round % 2 == 0 { src } else { copy };
        let k = if round == 3 {
            e.graph.add("Invert", NodeKind::Invert(Box::default()), vec![Some(rd), None], [0.0, 0.0])
        } else {
            kernel(&mut e, &format!("{src}// {round}\n"), vec![Some(rd), None])
        };
        let _ = grab(&mut e, k, 0);
        match e.graph.get_mut(k).map(|n| &mut n.kind) {
            Some(NodeKind::Kernel(kp)) => kp.mix = 0.999,
            Some(NodeKind::Invert(ip)) => ip.mix = 0.999,
            _ => {}
        }
        // every tile computed, then one tile read back (it waits for the whole queue)
        e.graph.rehash(&e.sources);
        let (gx, gy) = tile_grid(3840, 2160);
        let ts: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
        let t0 = std::time::Instant::now();
        e.begin_frame();
        let refs = e.eval(k, RGBA, 0, &ts);
        e.end_frame();
        let _ = e.read_tiles_half(&refs[..1]);
        println!(
            "4K, {}, chunks of {}: {:.2} ms",
            ["7x7 kernel", "copy kernel", "7x7 kernel", "Invert node"][round],
            adam_engine::kernel::KERNEL_CHUNK,
            t0.elapsed().as_secs_f64() * 1e3
        );
    }
}

/// A soft disc (full-resolution coordinates: the same picture at every level).
const DISC: &str = "// @input none\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    let d = distance(vec2<f32>(G.x, G.y), vec2<f32>(1300.0, 420.0));\n    let v = 1.0 - smoothstep(150.0, 450.0, d);\n    return vec4<f32>(v, v * 0.5, 0.2, 1.0);\n}\n";

/// `@probe`: one pixel of a blurred plate read by every tile, at full resolution and at proxy
/// levels, equal to that pixel of the plate itself; the far fixed read it replaces is not
/// constant across tiles (why probes exist), and the check warns about it.
#[test]
fn probe_reads_one_full_resolution_pixel_for_every_tile() {
    let Some(mut e) = engine() else { return };
    let disc = generator(&mut e, DISC, 1920, 804);
    let blur = e.graph.add("Blur", NodeKind::Blur, vec![Some(disc)], [0.0, 0.0]);
    e.graph.get_mut(blur).unwrap().params[0] = 79.0;
    let probe = kernel(&mut e, "// @input A\n// @probe t = A at (1480, 314)\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return P.t;\n}\n", vec![Some(blur), None]);
    // the blurred plate at full resolution, at the pixel containing (1480, 314) (rows from the top)
    let (w, h, plate) = grab(&mut e, blur, 0);
    assert_eq!((w, h), (1920, 804));
    let want = plate[(h - 1 - 314) * w + 1480];
    assert!(want[0] > 0.05 && want[0] < 0.95, "the point should sit on the disc's soft edge: {want:?}");
    for level in [0, 1, 2] {
        e.clear_cache();
        let (lw, lh, got) = grab(&mut e, probe, level);
        assert_eq!((lw as u32, lh as u32), level_size(1920, 804, level));
        let off = got.iter().filter(|v| **v != want).count();
        assert_eq!(off, 0, "level {level}: {off} pixels differ from {want:?} (first: {:?})", got.iter().find(|v| **v != want));
    }
    assert!(e.frame_errors.is_empty(), "{:?}", e.frame_errors);
    // the far fixed read: clamped to each tile's neighbours, so it changes from tile to tile
    let far = "// @input A\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return A(vec2<i32>(1480, 314));\n}\n";
    let warnings = adam_engine::kernel::check(far).unwrap().warnings;
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    let k = kernel(&mut e, far, vec![Some(blur), None]);
    let (_, _, got) = grab(&mut e, k, 0);
    let mut distinct: Vec<[u32; 4]> = got.iter().map(|v| v.map(f32::to_bits)).collect();
    distinct.sort_unstable();
    distinct.dedup();
    assert!(distinct.len() > 1, "a far fixed read gave the same value everywhere");
    assert!(got.iter().any(|v| *v != want), "a far fixed read gave the probe's value everywhere");
}

/// A probe's position from a keyed vec2 setting follows the key (the hash changes with it), and
/// a point outside the image reads the nearest edge pixel; kernel_check and kernel_test (the
/// agents' tools) see the probes.
#[test]
fn probe_position_follows_a_keyed_setting() {
    let Some(mut e) = engine() else { return };
    // each pixel holds its own full-resolution column and row (from the bottom)
    let coords = generator(&mut e, "// @input none\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return vec4<f32>(floor(G.x), floor(G.y), 0.0, 1.0);\n}\n", 1920, 804);
    let src = "// @input A\n// @param spot: vec2 = (100, 100)\n// @probe v = A at spot\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return P.v;\n}\n";
    let k = kernel(&mut e, src, vec![Some(coords), None]);
    for (c, keys) in [(0, [(1.0, 200.25), (10.0, 1500.75)]), (1, [(1.0, 100.0), (10.0, 600.5)])] {
        let mut curve = adam_engine::Curve::default();
        for (f, v) in keys {
            curve.set_key(f, v);
        }
        e.graph.get_mut(k).unwrap().anim.insert(format!("/kind/Kernel/values/spot/{c}"), curve);
    }
    let mut hashes = Vec::new();
    for (f, want) in [(1, [200.0, 100.0]), (10, [1500.0, 600.0])] {
        e.set_frame(f);
        for level in [0, 2] {
            let (_, _, got) = grab(&mut e, k, level);
            assert!(got.iter().all(|v| *v == [want[0], want[1], 0.0, 1.0]), "frame {f}, level {level}: {:?}", got[0]);
        }
        hashes.push(e.graph.get(k).unwrap().hash);
    }
    assert_ne!(hashes[0], hashes[1]);
    // outside the image: the nearest edge pixel (column 0, the top row)
    let edge = kernel(&mut e, "// @input A\n// @probe v = A at (-50, 5000)\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return P.v;\n}\n", vec![Some(coords), None]);
    let (_, _, got) = grab(&mut e, edge, 1);
    assert!(got.iter().all(|v| *v == [0.0, 803.0, 0.0, 1.0]), "{:?}", got[0]);
    // the tools
    let cat: adam_engine::agent::Catalog = Vec::new();
    let r = adam_engine::agent::call(&mut e, &cat, "kernel_check", &json!({"source": src})).unwrap();
    assert_eq!(r["probes"], json!([{"name": "v", "input": "A", "at": "spot", "read_as": "P.v"}]), "{r}");
    assert_eq!(r["warnings"], json!([]));
    let r = adam_engine::agent::call(&mut e, &cat, "kernel_check", &json!({"source": "// @input A, B, C\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return A(p) * C(vec2i(1480, 490)).g;\n}"})).unwrap();
    assert_eq!((r["ok"].clone(), r["warnings"][0]["line"].clone(), r["warnings"][0]["col"].clone()), (json!(true), json!(3), json!(21)), "{r}");
    // on kernel_test's ramp (u, v, 1 - u, 1), 256 × 256: one value everywhere
    let r = adam_engine::agent::call(&mut e, &cat, "kernel_test", &json!({"source": "// @input A\n// @probe c = A at (100, 50)\nfn kernel(p: vec2<i32>) -> vec4<f32> {\n    return P.c;\n}\n"})).unwrap();
    assert_eq!(r["ok"], true, "{r}");
    let (min, max) = (r["stats"]["r"]["min"].as_f64().unwrap(), r["stats"]["r"]["max"].as_f64().unwrap());
    assert!(min == max && (min - 100.5 / 256.0).abs() < 1e-3, "{r}");
}

/// The photo adjustments on float pictures: a neutral setting changes nothing (highlights and
/// colours outside the gamut included), a highlight keeps its level, and a ramp finer than 8 bits
/// comes through in steps of a 16-bit float, never backwards.
#[test]
fn photo_adjustments_keep_float_values() {
    use adam_engine::PhotoAdjustParams;

    let Some(mut e) = engine() else { return };
    e.exact = true;
    // three rows of the same 128 colours: in 0..1, four times brighter, and with a channel below 0
    let src = generator(
        &mut e,
        "// @input none
fn kernel(p: vec2<i32>) -> vec4<f32> {
    let t = f32(p.x) / 128.;
    let c = vec3<f32>(0.2 + 0.8 * t, 0.5, 0.9 - 0.7 * t);
    let n = c / max(c.r, max(c.g, c.b));
    if (p.y == 0) { return vec4<f32>(n, 1.); }
    if (p.y == 1) { return vec4<f32>(n * 4., 1.); }
    if (p.y == 2) { return vec4<f32>(n.r * 6., n.g, -0.05 * t, 1.); }
    // a grey ramp whose steps are 1/65536
    return vec4<f32>(vec3<f32>(0.4 + f32(p.x) / 65536.), 1.);
}",
        128,
        4,
    );
    let input = grab(&mut e, src, 0).2;
    let row = |img: &[[f32; 4]], y: usize| img[(3 - y) * 128..(4 - y) * 128].to_vec();
    let neutral = |kind| PhotoAdjustParams { kind, space: 1, primaries: 1, pf_density: 0.0, bc_mode: 2, bc_key: 0.6, ..Default::default() };
    let run = |e: &mut Engine, p: PhotoAdjustParams| {
        let n = e.graph.add("Adjust", NodeKind::PhotoAdjust(Box::new(p)), vec![Some(src), None], [0.; 2]);
        grab(e, n, 0).2
    };
    for kind in [4, 10, 11, 12, 13] {
        let d = worst(&run(&mut e, neutral(kind)), &input);
        assert!(d < 2e-3, "{}: a neutral setting moves a value by {d}", adam_engine::PHOTO_ADJUSTMENTS[kind as usize]);
    }
    let set = |kind| {
        let mut p = neutral(kind);
        (p.vib_amount, p.vib_saturation, p.pf_color, p.pf_density) = (60.0, 15.0, [0.9, 0.5, 0.1], 0.4);
        p.selc[0] = [0.3, -0.2, 0.1, 0.0];
        p
    };
    for kind in [9, 11, 12, 13] {
        let name = adam_engine::PHOTO_ADJUSTMENTS[kind as usize];
        // (in the picture's own primaries, where the first row's largest channel is exactly 1)
        let out = run(&mut e, PhotoAdjustParams { primaries: 0, ..set(kind) });
        let (a, b) = (row(&out, 0), row(&out, 1));
        assert!(worst(&a, &row(&input, 0)) > 0.01, "{name} does nothing");
        let same = a.iter().zip(&b).flat_map(|(a, b)| (0..3).map(move |i| (4.0 * a[i] - b[i]).abs())).fold(0.0, f32::max);
        assert!(same < 8e-3, "{name}: a highlight four times brighter is off by {same}");
    }
    for p in [set(12), PhotoAdjustParams { brightness: 40.0, contrast: 50.0, ..neutral(4) }] {
        let ramp = row(&run(&mut e, p.clone()), 3);
        let steps: Vec<f32> = ramp.windows(2).map(|w| w[1][1] - w[0][1]).collect();
        assert!(steps.iter().all(|&s| (0.0..=1.0 / 2048.0).contains(&s)), "{}: {steps:?}", adam_engine::PHOTO_ADJUSTMENTS[p.kind as usize]);
        assert!(ramp[127][1] - ramp[0][1] > 0.5 * 127.0 / 65536.0);
    }
}
