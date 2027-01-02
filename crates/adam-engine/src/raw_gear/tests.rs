//! The Gear demosaicing of a RAW as its Read opens it (ported with the chain from the Gear photo
//! editor's tests).

use super::*;

/// A flat colour comes back as it is, whatever the pattern and the balance.
#[test]
fn flat_colour_survives() {
    let (r, g, b) = (0.2f32, 0.5, 0.1);
    for pos in
        [[[0, 0], [1, 0], [0, 1], [1, 1]], [[1, 1], [0, 1], [1, 0], [0, 0]], [[1, 0], [0, 0], [1, 1], [0, 1]], [[0, 1], [0, 0], [1, 1], [1, 0]]]
    {
        let quads = vec![[r, g, g, b]; 24 * 20];
        let out = demosaic(&quads, 24, 20, pos, [2.1, 1.0, 1.6]);
        assert_eq!(out.len(), 48 * 40);
        for px in &out {
            assert!((px[0] - r).abs() < 1e-5 && (px[1] - g).abs() < 1e-5 && (px[2] - b).abs() < 1e-5, "{pos:?}: {px:?}");
        }
    }
}

/// A fully burnt area comes back as a neutral white once balanced, at the highest ceiling (red's
/// here): nothing is cut at the sensor's white any more.
#[test]
fn burnt_is_a_neutral_white() {
    let wb = [2.1f32, 1.0, 1.6];
    let quads = vec![[1.0f32; 4]; 24 * 20];
    for px in demosaic(&quads, 24, 20, [[0, 0], [1, 0], [0, 1], [1, 1]], wb) {
        let balanced = [px[0] * wb[0], px[1] * wb[1], px[2] * wb[2]];
        assert!((balanced[0] - balanced[1]).abs() < 1e-4 && (balanced[2] - balanced[1]).abs() < 1e-4, "{balanced:?}");
        assert!((balanced[1] - 2.1).abs() < 0.01, "{balanced:?}");
    }
}

/// Dark branches in front of a burnt sky (upright, slanted, crossing): no more colour comes out
/// along them than the demosaicing gives the same branches on a sky that is not burnt (left
/// at the sensor's own ceilings, far apart once balanced, the sky fringed them with blue).
#[test]
fn branches_on_a_burnt_sky_take_no_colour() {
    let wb = [2.1f32, 1.0, 1.6];
    let (qw, qh) = (48usize, 40usize);
    let branch = |qx: usize, qy: usize| qx == 12 || qx == 20 + qy / 2 || qy == 30 || (qx + qy) == 70;
    // the furthest apart the three colours of a pixel are, as a share of the sky's white
    let colour = |sky: [f32; 4], white: f32| {
        let quads: Vec<[f32; 4]> =
            (0..qw * qh).map(|i| if branch(i % qw, i / qw) { [0.02, 0.04, 0.04, 0.03].map(|v| v * white / 2.1) } else { sky }).collect();
        let out = demosaic(&quads, qw, qh, [[0, 0], [1, 0], [0, 1], [1, 1]], wb);
        let mut worst = 0f32;
        for px in &out {
            let b = [px[0] * wb[0], px[1] * wb[1], px[2] * wb[2]];
            worst = worst.max(b[0].max(b[1]).max(b[2]) - b[0].min(b[1]).min(b[2]));
        }
        worst / white
    };
    // a neutral sky under every ceiling, then the same burnt on the three colours
    let unburnt = colour([0.9 / 2.1, 0.9, 0.9, 0.9 / 1.6], 0.9);
    let burnt = colour([1.0; 4], 2.1);
    assert!(burnt <= unburnt * 1.05 + 0.01, "colours {burnt} of the white apart on a burnt sky, {unburnt} on one that is not");
}

/// A bright neutral gradient that burns the green then the blue (red goes on): demosaiced, it
/// is the gradient still, rising above the sensor's white, with no colour of its own, right up
/// to the last hundredths under the highest ceiling (red's, 2 here). There it comes to the
/// plain white: still neutral, still rising, between what the scene was and that white.
#[test]
fn a_burnt_gradient_keeps_its_relief() {
    let wb = [2.0f32, 1.0, 1.5];
    let (qw, qh) = (96usize, 24usize);
    // the scene, balanced: 0.4 to 1.9 from left to right; what the sensor reads, cut at 1
    let scene = |qx: usize| 0.4 + 1.5 * qx as f32 / (qw - 1) as f32;
    let quads: Vec<[f32; 4]> = (0..qw * qh)
        .map(|i| {
            let v = scene(i % qw);
            [(v / wb[0]).min(1.0), v.min(1.0), v.min(1.0), (v / wb[2]).min(1.0)]
        })
        .collect();
    let out = demosaic(&quads, qw, qh, [[0, 0], [1, 0], [0, 1], [1, 1]], wb);
    for qy in 4..qh - 4 {
        let mut before = 0f32;
        for qx in 4..qw - 4 {
            let px = out[(qy * 2) * qw * 2 + qx * 2];
            let balanced = [px[0] * wb[0], px[1] * wb[1], px[2] * wb[2]];
            let want = scene(qx);
            for (c, v) in balanced.iter().enumerate() {
                if want < 0.9 * 2.0 {
                    assert!((v - want).abs() < 0.04, "quad {qx}: colour {c} is {v} for {want}");
                } else {
                    assert!(*v > want - 0.04 && *v < 2.0 + 0.04, "quad {qx}: colour {c} is {v} for {want}, on its way to 2");
                    assert!((v - balanced[1]).abs() < 0.04, "quad {qx}: colour {c} is {v} beside a green of {}", balanced[1]);
                }
            }
            assert!(balanced[1] > before - 0.01, "quad {qx}: {} after {before}", balanced[1]);
            before = balanced[1];
        }
    }
}

/// Each photosite keeps its own value: the red of a quad lands where `pos` says.
#[test]
fn photosites_keep_their_place() {
    let pos = [[1, 0], [0, 0], [1, 1], [0, 1]];
    let (qw, qh) = (24usize, 20usize);
    let quads: Vec<[f32; 4]> = (0..qw * qh)
        .map(|i| {
            let v = 0.1 + 0.3 * (i % qw) as f32 / qw as f32;
            [v, v * 0.9, v * 0.8, v * 0.7]
        })
        .collect();
    let out = demosaic(&quads, qw, qh, pos, [1.9, 1.0, 1.4]);
    for qy in 0..qh {
        for qx in 0..qw {
            let q = quads[qy * qw + qx];
            for (k, c) in [(0usize, 0usize), (1, 1), (2, 1), (3, 2)] {
                let (x, y) = (qx * 2 + pos[k][0] as usize, qy * 2 + pos[k][1] as usize);
                assert!((out[y * qw * 2 + x][c] - q[k]).abs() < 1e-5);
            }
        }
    }
}

/// The pattern of an X-T3.
const XT3: XTrans = XTrans([1, 1, 0, 1, 1, 2, 1, 1, 2, 1, 1, 0, 2, 0, 1, 0, 2, 1, 1, 1, 2, 1, 1, 0, 1, 1, 0, 1, 1, 2, 0, 2, 1, 2, 0, 1]);

/// A 6 × 6 mosaic: a flat colour comes back as it is, not balanced; a fully burnt area is a
/// neutral white once balanced, at the highest ceiling (red's here), as on the 2 × 2 mosaic;
/// and a burnt green under a red and a blue still read is rebuilt above the sensor's white,
/// between the two.
#[test]
fn a_6_by_6_mosaic_is_demosaiced_here() {
    let (w, h) = (48, 36);
    let wb = [2.1f32, 1.0, 1.6];
    let flat = [0.2f32, 0.5, 0.1];
    let values: Vec<f32> = (0..w * h).map(|i| flat[XT3.color(i % w, i / w)]).collect();
    for px in demosaic_xtrans(&values, w, h, XT3, wb, Lens::Correct(None), None, &|_| {}).0 {
        assert!((px[0] - flat[0]).abs() < 1e-5 && (px[1] - flat[1]).abs() < 1e-5 && (px[2] - flat[2]).abs() < 1e-5, "{px:?}");
    }
    for px in demosaic_xtrans(&vec![1.0f32; w * h], w, h, XT3, wb, Lens::Correct(None), None, &|_| {}).0 {
        let balanced = [px[0] * wb[0], px[1] * wb[1], px[2] * wb[2]];
        assert!(balanced.iter().all(|v| (v - 2.1).abs() < 0.01), "{balanced:?}");
    }
    // green burnt (1), red and blue read 0.3 and 0.4 (0.63 and 0.64 once balanced, a third of
    // their ceilings: the tint is whole there)
    let lit = [0.3f32, 1.0, 0.4];
    let values: Vec<f32> = (0..w * h).map(|i| lit[XT3.color(i % w, i / w)]).collect();
    let out = demosaic_xtrans(&values, w, h, XT3, wb, Lens::Correct(None), None, &|_| {}).0;
    for y in 6..h - 6 {
        for x in 6..w - 6 {
            let px = out[y * w + x];
            let b = [px[0] * wb[0], px[1] * wb[1], px[2] * wb[2]];
            assert!((b[0] - 0.63).abs() < 1e-3 && (b[2] - 0.64).abs() < 1e-3, "({x}, {y}): {b:?}");
            // the mean of the two, no longer cut at the sensor's white... where green read
            // more than they do, it is kept (never lowered)
            assert!((b[1] - 1.0).abs() < 1e-3, "({x}, {y}): {b:?}");
        }
    }
    let lit = [0.6f32, 1.0, 0.8];
    let values: Vec<f32> = (0..w * h).map(|i| lit[XT3.color(i % w, i / w)]).collect();
    let out = demosaic_xtrans(&values, w, h, XT3, wb, Lens::Correct(None), None, &|_| {}).0;
    for y in 6..h - 6 {
        for x in 6..w - 6 {
            let px = out[y * w + x];
            let b = [px[0] * wb[0], px[1] * wb[1], px[2] * wb[2]];
            // red 1.26, blue 1.28 once balanced: green raised above its ceiling, to them
            assert!(b[1] > 1.2 && b[1] <= b[0].max(b[2]) + 1e-3 && b[1] >= b[0].min(b[2]) - 1e-3, "({x}, {y}): {b:?}");
        }
    }
}

#[test]
fn the_lens_can_be_left_as_it_is() {
    let (w, h) = (96, 72);
    let wb = [2.0f32, 1.0, 1.5];
    // edges all over, red and blue not where green is
    let at = |x: f32, y: f32| 0.3 + 0.2 * ((x * 0.31).sin() * (y * 0.27).cos()).signum();
    let values: Vec<f32> = (0..w * h)
        .map(|i| {
            let (x, y) = ((i % w) as f32, (i / w) as f32);
            match XT3.color(i % w, i / w) {
                0 => 0.5 * at(x * 0.97, y * 0.97),
                1 => at(x, y),
                _ => 0.7 * at(x * 1.03, y * 1.03),
            }
        })
        .collect();
    let out = demosaic_xtrans(&values, w, h, XT3, wb, Lens::Leave, None, &|_| {}).0;
    for (i, px) in out.iter().enumerate() {
        let c = XT3.color(i % w, i / w);
        assert!((px[c] - values[i]).abs() < 1e-6, "photosite {i}: {} for {}", px[c], values[i]);
    }
}

/// The lens of a 2 × 2 file (`GEAR_COMP_TEST_RAW_BAYER`) measured and taken out, in a few
/// seconds; with `GEAR_COMP_TEST_DUMP` (a folder) the classical demosaicing of the mosaic
/// corrected is written there (`lens.f32`: w, h as two u32, then camera RGB, not balanced),
/// the field (`lens.txt`), the quads corrected (`quads.f32`) and the picture with the axial
/// aberration next to the highlights taken out too (`axial.f32`), for the study's sheets.
#[test]
#[ignore = "needs a RAW file"]
fn lens_of_a_real_bayer_file() {
    let Some(path) = std::env::var_os("GEAR_COMP_TEST_RAW_BAYER").map(std::path::PathBuf::from) else { return };
    let raw::RawRead::Quads(meta, mut quads) = raw::read_raw_or_mosaic(&path).unwrap() else { panic!("not a 2 x 2 mosaic") };
    let (meta, q) = leaf::upright(meta, quads, &path);
    quads = q;
    let meta = camera_colour::corrected(meta);
    let (qw, qh) = (meta.width as usize / 2, meta.height as usize / 2);
    let t = std::time::Instant::now();
    // GEAR_COMP_TEST_LENS_OFF: the same picture with the lens left as it is, for a sheet's "before"
    let field = if std::env::var_os("GEAR_COMP_TEST_LENS_OFF").is_some() { None } else { take_out_lens(&mut quads, qw, qh, meta.pos) };
    let secs = t.elapsed().as_secs_f32();
    eprintln!("{} {}: {} x {}, lens in {secs:.1} s: {field:?}", meta.make, meta.model, 2 * qw, 2 * qh);
    if let Some(f) = field {
        // along the radius, towards each corner, the radial part of each colour's shift (photosites)
        for (c, name) in [(0, "red"), (2, "blue")] {
            let mut line = format!("  {name} at r 0.25 / 0.5 / 0.75 / 1:");
            for r in [0.25, 0.5, 0.75, 1.0] {
                let mut sum = 0.0;
                for (sx, sy) in [(1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)] {
                    let (ux, uy) = (sx * qw as f64 / f.radius, sy * qh as f64 / f.radius);
                    let (x, y) = (f.centre[0] + r * ux * f.radius, f.centre[1] + r * uy * f.radius);
                    let d = f.shift(c, x, y);
                    sum += (d[0] * ux + d[1] * uy) / 4.0;
                }
                line += &format!(" {sum:+.2}");
            }
            eprintln!(
                "{line}; offset ({:+.2}, {:+.2}); largest {:.2}",
                if c == 0 { f.red.offset[0] } else { f.blue.offset[0] },
                if c == 0 { f.red.offset[1] } else { f.blue.offset[1] },
                f.largest(2 * qw, 2 * qh)
            );
        }
    }
    if let Some(dir) = std::env::var_os("GEAR_COMP_TEST_DUMP").map(std::path::PathBuf::from) {
        let rgb = demosaic(&quads, qw, qh, meta.pos, meta.wb);
        let mut bytes = Vec::with_capacity(8 + rgb.len() * 12);
        bytes.extend_from_slice(&(2 * qw as u32).to_le_bytes());
        bytes.extend_from_slice(&(2 * qh as u32).to_le_bytes());
        for px in &rgb {
            for c in px {
                bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
        std::fs::write(dir.join("lens.f32"), bytes).unwrap();
        // and with the axial aberration next to the highlights taken out (`axial.f32`)
        let mut axial = rgb.clone();
        let t = std::time::Instant::now();
        take_out_axial(&mut axial, &quads, qw, qh, &meta);
        eprintln!("axial in {:.1} s", t.elapsed().as_secs_f32());
        let mut bytes = Vec::with_capacity(8 + axial.len() * 12);
        bytes.extend_from_slice(&(2 * qw as u32).to_le_bytes());
        bytes.extend_from_slice(&(2 * qh as u32).to_le_bytes());
        for px in &axial {
            for c in px {
                bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
        std::fs::write(dir.join("axial.f32"), bytes).unwrap();
        std::fs::write(
            dir.join("lens.txt"),
            format!(
                "wb {:?}
seconds {:.2}
largest {:.3}
{field:?}
",
                meta.wb,
                secs,
                field.map_or(0.0, |f| f.largest(2 * qw, 2 * qh))
            ),
        )
        .unwrap();
        // the quads corrected (half width, half height as two u32, then the four values of each quad), for
        // measuring what is left with another estimator
        let mut m = Vec::with_capacity(8 + quads.len() * 16);
        m.extend_from_slice(&(qw as u32).to_le_bytes());
        m.extend_from_slice(&(qh as u32).to_le_bytes());
        for q in &quads {
            for c in q {
                m.extend_from_slice(&c.to_le_bytes());
            }
        }
        std::fs::write(dir.join("quads.f32"), m).unwrap();
    }
}

/// An X-T5 file through the learnt network on the card (`GEAR_COMP_TEST_RAW`): it is used, in
/// a few seconds, and the picture is the classical one's within what a noise reduction
/// changes (the same means of red, green and blue within 2 %). With `GEAR_COMP_TEST_DUMP`
/// (a folder) both pictures are written there (`learnt.f32`, `classical.f32`: w, h as two u32,
/// then camera RGB, not balanced, lens left), for the study's sheets, before the check.
#[test]
#[ignore = "needs a RAW file and the graphics card"]
fn learnt_on_a_real_file() {
    let Some(path) = std::env::var_os("GEAR_COMP_TEST_RAW").map(std::path::PathBuf::from) else { return };
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::from_env().unwrap_or(desc.backends);
    let inst = wgpu::Instance::new(desc);
    let adapter = block_on(
        inst.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() }),
    )
    .unwrap();
    let (device, queue) =
        block_on(adapter.request_device(&wgpu::DeviceDescriptor { required_limits: adapter.limits(), ..Default::default() })).unwrap();
    set_card(device, queue);
    let raw::RawRead::Mosaic(meta, mosaic) = raw::read_raw_or_mosaic(&path).unwrap() else { panic!("not a 6 x 6 mosaic") };
    let (w, h) = (mosaic.width as usize, mosaic.height as usize);
    let p = XTrans(mosaic.pattern);
    let t = std::time::Instant::now();
    let (learnt, by) =
        demosaic_xtrans(&mosaic.values, w, h, p, meta.wb, Lens::Leave, Some((meta.iso as f32, meta.orientation, learnt_calibrated(&meta))), &|_| {});
    eprintln!("{w} x {h} ISO {}, orientation {}: learnt in {:.1} s", meta.iso, meta.orientation, t.elapsed().as_secs_f32());
    assert!(by, "the network made the picture");
    let (classical, _) = demosaic_xtrans(&mosaic.values, w, h, p, meta.wb, Lens::Leave, None, &|_| {});
    if let Some(dir) = std::env::var_os("GEAR_COMP_TEST_DUMP").map(std::path::PathBuf::from) {
        for (name, v) in [("learnt.f32", &learnt), ("classical.f32", &classical)] {
            let mut bytes = Vec::with_capacity(8 + v.len() * 12);
            bytes.extend_from_slice(&(w as u32).to_le_bytes());
            bytes.extend_from_slice(&(h as u32).to_le_bytes());
            for px in v.iter() {
                for c in px {
                    bytes.extend_from_slice(&c.to_le_bytes());
                }
            }
            std::fs::write(dir.join(name), bytes).unwrap();
        }
    }
    // the same pixels on both sides (those well under the white on the classical picture): a
    // threshold taken on each picture would keep different places once the noise is gone
    let keep: Vec<bool> = classical.iter().map(|px| px.iter().all(|c| *c < 0.4)).collect();
    let mean = |v: &[[f32; 3]]| {
        let mut s = [0f64; 3];
        for (px, _) in v.iter().zip(&keep).filter(|(_, k)| **k) {
            for c in 0..3 {
                s[c] += px[c] as f64;
            }
        }
        s
    };
    let (a, b) = (mean(&learnt), mean(&classical));
    for c in 0..3 {
        assert!((a[c] / b[c] - 1.0).abs() < 0.02, "colour {c}: {} against {}", a[c], b[c]);
    }
}

/// A 2 × 2 file through the learnt network on the card (`GEAR_COMP_TEST_RAW_BAYER`): it is
/// used, and the picture is the classical one's within what a noise reduction changes (the same
/// means of red, green and blue within 2 %). With `GEAR_COMP_TEST_DUMP` both pictures are
/// written there (`learnt_bayer.f32`, `classical_bayer.f32`, as above). With
/// `GEAR_COMP_TEST_LENS` the lens is taken out of the mosaic first, as the app does.
#[test]
#[ignore = "needs a RAW file and the graphics card"]
fn learnt_bayer_on_a_real_file() {
    let Some(path) = std::env::var_os("GEAR_COMP_TEST_RAW_BAYER").map(std::path::PathBuf::from) else { return };
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::from_env().unwrap_or(desc.backends);
    let inst = wgpu::Instance::new(desc);
    let adapter = block_on(
        inst.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() }),
    )
    .unwrap();
    let (device, queue) =
        block_on(adapter.request_device(&wgpu::DeviceDescriptor { required_limits: adapter.limits(), ..Default::default() })).unwrap();
    set_card(device, queue);
    let raw::RawRead::Quads(meta, mut quads) = raw::read_raw_or_mosaic(&path).unwrap() else { panic!("not a 2 x 2 mosaic") };
    assert!(!meta.linear, "a linear file");
    let (qw, qh) = (meta.width as usize / 2, meta.height as usize / 2);
    let (w, h) = (qw * 2, qh * 2);
    if std::env::var_os("GEAR_COMP_TEST_LENS").is_some() {
        eprintln!("lens: {:?}", take_out_lens(&mut quads, qw, qh, meta.pos).map(|f| f.largest(w, h)));
    }
    let day = meta.wb_daylight();
    eprintln!(
        "{} {}: {w} x {h} ISO {}, orientation {}, daylight balance {:.4} / 1 / {:.4}",
        meta.make, meta.model, meta.iso, meta.orientation, day[0], day[2]
    );
    let t = std::time::Instant::now();
    let learnt = learnt_bayer(&quads, qw, qh, &meta, &|_| {}).expect("the network made the picture");
    eprintln!("learnt in {:.1} s", t.elapsed().as_secs_f32());
    let (classical, _, _) = demosaic_measured(&quads, qw, qh, meta.pos, meta.wb);
    let write = |dir: &std::path::Path, name: &str, v: &[[f32; 3]]| {
        let mut bytes = Vec::with_capacity(8 + v.len() * 12);
        bytes.extend_from_slice(&(w as u32).to_le_bytes());
        bytes.extend_from_slice(&(h as u32).to_le_bytes());
        for px in v.iter() {
            for c in px {
                bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
        std::fs::write(dir.join(name), bytes).unwrap();
    };
    if let Some(dir) = std::env::var_os("GEAR_COMP_TEST_DUMP").map(std::path::PathBuf::from) {
        write(&dir, "learnt_bayer.f32", &learnt);
        write(&dir, "classical_bayer.f32", &classical);
    }
    let keep: Vec<bool> = classical.iter().map(|px| px.iter().all(|c| *c < 0.4)).collect();
    let mean = |v: &[[f32; 3]]| {
        let mut s = [0f64; 3];
        for (px, _) in v.iter().zip(&keep).filter(|(_, k)| **k) {
            for c in 0..3 {
                s[c] += px[c] as f64;
            }
        }
        s
    };
    let (a, b) = (mean(&learnt), mean(&classical));
    eprintln!("means learnt / classical: R {:.4}, G {:.4}, B {:.4}", a[0] / b[0], a[1] / b[1], a[2] / b[2]);
    for c in 0..3 {
        assert!((a[c] / b[c] - 1.0).abs() < 0.02, "colour {c}: {} against {}", a[c], b[c]);
    }
}

fn block_on<F: std::future::Future>(f: F) -> F::Output {
    let mut f = std::pin::pin!(f);
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    loop {
        if let std::task::Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::yield_now();
    }
}

/// What a Read asks is told by its source's stamp: the engine's own photosites, or the Gear
/// demosaicing and its options (Deep Denoise asked, whether or not the network made the picture).
#[test]
fn the_stamp_tells_what_was_asked() {
    let base = "C:/raw|one learnt|12|34";
    assert_eq!(GearOptions::asked(&format!("{base}|raw")), None);
    assert_eq!(GearOptions::asked("C:/a.exr|12|34|0|Linear"), None);
    for o in
        [GearOptions::default(), GearOptions { lateral: false, purple: true, deep: true }, GearOptions { lateral: true, purple: false, deep: false }]
    {
        let s = format!("{base}|{}", o.words());
        assert_eq!(GearOptions::asked(&s), Some(o), "{s}");
        assert_eq!(GearOptions::asked(&format!("{s} learnt")), Some(o), "{s} learnt");
    }
    assert!(!GearOptions::default().deep, "Deep Denoise is never on by default");
    assert_eq!(GearOptions::of(Some(&raw::RawParams::for_read())), Some(GearOptions::default()));
    assert_eq!(GearOptions::of(Some(&raw::RawParams::default())), Some(GearOptions::default()), "the settings a Read starts with");
    assert_eq!(GearOptions::of(Some(&raw::RawParams { demosaic: raw::FAST.into(), ..Default::default() })), None, "the fast way: the engine's photosites");
    assert_eq!(GearOptions::of(None), None, "a Read that does not develop");
}

/// The camera RGB of a source demosaiced here (one quad R, G, G, B per pixel, as half floats).
fn rgb_of(src: &Source) -> Vec<[f32; 3]> {
    let data = src.memory_data().expect("held in memory");
    let (w, h) = (src.width as usize, src.height as usize);
    let t = crate::TILE as usize;
    let slot = crate::SLOT_U32 as usize;
    let float = data.is_float();
    let hf = |b: u32| half::f16::from_bits(b as u16).to_f32();
    let mut out = vec![[0f32; 3]; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, px) in row.iter_mut().enumerate() {
            let tile = data.tile(crate::TileCoord { tx: (x / t) as u32, ty: (y / t) as u32 });
            let o = ((y % t) * t + x % t) * 2;
            *px = if float {
                [f32::from_bits(tile[o]), f32::from_bits(tile[o + 1]), f32::from_bits(tile[slot + o + 1])]
            } else {
                [hf(tile[o]), hf(tile[o] >> 16), hf(tile[o + 1] >> 16)]
            };
        }
    });
    out
}

/// A real file (its path in GEAR_COMP_TEST_RAW, the decoding library beside the tests or in
/// GEAR_RAW_DLL): opened both ways, the same picture size, the Gear one as RGB held in memory (a
/// 2 × 2 or a 6 × 6 mosaic; a linear DNG: the engine's source both ways), its highlights rebuilt.
/// With `GEAR_COMP_TEST_DUMP` (a folder) the picture is written there (`comp.f32`: w, h as two
/// u32, then camera RGB, not balanced), to be compared with the photo editor's; `GEAR_COMP_TEST_LENS_OFF`
/// leaves the lens as it is.
#[test]
#[ignore = "needs a RAW file"]
fn real_file_opens_both_ways() {
    let Some(path) = std::env::var_os("GEAR_COMP_TEST_RAW").map(std::path::PathBuf::from) else { return };
    let a = open_as(&path, None).unwrap();
    let ma = a.raw.clone().unwrap();
    let lens = std::env::var_os("GEAR_COMP_TEST_LENS_OFF").is_none();
    let opts = GearOptions { lateral: lens, purple: lens, deep: false };
    let t = std::time::Instant::now();
    let b = open_as(&path, Some(opts)).unwrap();
    let mb = b.raw.clone().unwrap();
    eprintln!("{} {}: {} x {}, opened in {:.1} s", mb.make, mb.model, mb.width, mb.height, t.elapsed().as_secs_f32());
    assert_eq!((ma.width, ma.height), (mb.width, mb.height));
    assert!(mb.linear && (b.width, b.height) == (mb.width, mb.height));
    assert!(!a.is_memory() && (b.is_memory() || ma.linear));
    assert_eq!(GearOptions::asked(b.file_stamp()), Some(opts));
    assert_eq!(GearOptions::asked(a.file_stamp()), None);
    if b.is_memory() {
        assert!(rebuilt_highlights(&b) && !is_learnt(&b));
        if let Some(dir) = std::env::var_os("GEAR_COMP_TEST_DUMP").map(std::path::PathBuf::from) {
            let rgb = rgb_of(&b);
            let mut bytes = Vec::with_capacity(8 + rgb.len() * 12);
            bytes.extend_from_slice(&b.width.to_le_bytes());
            bytes.extend_from_slice(&b.height.to_le_bytes());
            for px in &rgb {
                for c in px {
                    bytes.extend_from_slice(&c.to_le_bytes());
                }
            }
            std::fs::write(dir.join("comp.f32"), bytes).unwrap();
        }
    }
}
