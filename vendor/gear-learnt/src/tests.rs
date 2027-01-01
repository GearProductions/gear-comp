use super::*;

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

/// The study's test tile (96 × 96 photosites of a real X-T5 file at ISO 125, branches against a
/// burnt sun), its inputs, and what the training's own forward pass gives for it with these
/// half-float weights.
fn tile96() -> (Vec<f32>, Inputs, Vec<f32>) {
    let mosaic = floats(include_bytes!("../tests/data/tile96_mosaic.f32"));
    let want = floats(include_bytes!("../tests/data/tile96_out_sqrt.f32"));
    // tile96.json, written by the study's export
    let inputs = Inputs { wb: [1.890728476821192, 1.0, 1.7649006622516556], a: 4.517301114953343e-05, b: 3.239666678185148e-09, strength: 1.0, grain: 0.2 };
    (mosaic, inputs, want)
}

#[test]
fn the_embedded_network_reads() {
    let net = Net::xtrans_xt5().expect("the embedded network");
    assert_eq!((net.widths, net.pack, net.mid), ([64, 128, 256], 3, 4));
    assert!((net.default_grain - 0.2).abs() < 1e-6);
    // ISO 125 against the study's numbers
    let (a, b) = net.noise_at(125.0);
    assert!((a - 1.0 / 22425.69 * 125.0 / 125.0).abs() / a < 0.02, "{a}");
    assert!(b > 0.0);
    assert!(Net::read(b"GXN1\x00\x00\x00\x00").is_none());
}

/// The CPU pass gives what the training's forward pass gave (the PyTorch output is in HWC, the
/// square-root domain, balanced).
#[test]
fn the_cpu_pass_is_the_training_s() {
    let net = Net::xtrans_xt5().unwrap();
    let (mosaic, inputs, want) = tile96();
    let got = tile_cpu(&net, &mosaic, 96, inputs);
    let plane = 96 * 96;
    let mut worst = 0f32;
    let mut sum = 0f64;
    for p in 0..plane {
        for c in 0..3 {
            let d = (got[c * plane + p] - want[p * 3 + c]).abs();
            worst = worst.max(d);
            sum += d as f64;
        }
    }
    let mean = sum / (3 * plane) as f64;
    assert!(worst < 2e-4 && mean < 2e-5, "worst {worst}, mean {mean}");
}

/// Photosites at 0 with no noise floor (a file whose measured floor came out at 0): the picture
/// stays a picture, without the 0 / 0 that blackened whole places of a tile.
#[test]
fn a_zero_floor_on_black_photosites_gives_no_hole() {
    let net = Net::xtrans_xt5().unwrap();
    let (mut mosaic, mut inputs, _) = tile96();
    for v in mosaic.iter_mut().take(96 * 24) {
        *v = 0.0;
    }
    inputs.b = 0.0;
    let got = tile_cpu(&net, &mosaic, 96, inputs);
    assert!(got.iter().all(|v| v.is_finite()), "a NaN in the picture");
    let plane = 96 * 96;
    // the lower part, well lit, keeps its light
    let lit = (48 * 96..plane).filter(|p| got[plane + p] > 0.05).count();
    assert!(lit > plane / 4, "{lit} lit places");
}

#[test]
fn every_turn_of_the_pattern_is_found() {
    let net = Net::xtrans_xt5().unwrap();
    let p = net.pattern;
    let (w, h) = (66, 42);
    // the mosaic turned by each frame, then cropped: its pattern at (0, 0)
    for transpose in [false, true] {
        for flip_x in [false, true] {
            for flip_y in [false, true] {
                for (cx, cy) in [(0, 0), (1, 4), (5, 3)] {
                    let f = Frame { transpose, flip_x, flip_y, dx: 0, dy: 0 };
                    let (tw, th) = f.size(w, h);
                    // a mosaic of the trained pattern, w × h; seen through the frame as tw × th, cropped
                    let colour = |x: usize, y: usize| {
                        let (sx, sy) = f.source(x + cx, y + cy, w, h);
                        p[(sy % 6) * 6 + sx % 6]
                    };
                    let (gw, gh) = (tw - cx, th - cy);
                    // what a caller would hand: the turned, cropped mosaic's pattern; the network's
                    // frame is then the inverse turn
                    let seen: [u8; 36] = std::array::from_fn(|k| colour(k % 6, k / 6));
                    let g = Frame::find(&seen, gw, gh, &p).expect("a frame");
                    let (nw, nh) = g.size(gw, gh);
                    for y in 0..12.min(nh - g.dy) {
                        for x in 0..12.min(nw - g.dx) {
                            let (sx, sy) = g.source(x + g.dx, y + g.dy, gw, gh);
                            assert_eq!(colour(sx, sy), p[(y % 6) * 6 + x % 6], "{f:?} crop ({cx}, {cy})");
                        }
                    }
                }
            }
        }
    }
}

/// Cut in small tiles, the picture is the one of a single tile: the network's field of view stays
/// inside the margin, so the tiles join (and a mosaic cropped off the pattern's (0, 0) is found).
#[test]
fn tiles_join() {
    let net = Net::xtrans_xt5().unwrap();
    let (mosaic, inputs, _) = tile96();
    // 90 x 84 from (3, 0) of the tile: off the pattern's (0, 0), sides that are not multiples of 12
    let (w, h) = (90, 84);
    let crop: Vec<f32> = (0..w * h).map(|i| mosaic[(i / w) * 96 + 3 + i % w]).collect();
    let pat: [u8; 36] = std::array::from_fn(|k| net.pattern[(k / 6) * 6 + (k % 6 + 3) % 6]);
    let one = run_tiled(&net, &crop, w, h, &pat, 1, inputs, 504, 192, |t: &[f32]| Some(tile_cpu(&net, t, 504, inputs))).unwrap();
    let many = run_tiled(&net, &crop, w, h, &pat, 1, inputs, 228, 96, |t: &[f32]| Some(tile_cpu(&net, t, 228, inputs))).unwrap();
    // measured: 5e-7 with margins of 96 (0 from 120)
    let worst = one.iter().zip(&many).flat_map(|(a, b)| (0..3).map(move |c| (a[c] - b[c]).abs())).fold(0f32, f32::max);
    assert!(worst < 1e-5, "{worst}");
}

/// A picture with no burnt photosite is left as it is; a burnt one takes the classical path's
/// value, at least the sensor's white on its colour.
#[test]
fn only_burnt_places_are_protected() {
    let net = Net::xtrans_xt5().unwrap();
    let pattern = gear_demosaic::XTrans(net.pattern);
    let (w, h) = (192, 144);
    let mut values = vec![0.3f32; w * h];
    let mut pic = vec![[0.3f32; 3]; w * h];
    let before = pic.clone();
    assert_eq!(protect_highlights(&mut pic, &values, w, h, pattern, [1.9, 1.0, 1.8]), 0);
    assert!(pic == before);
    // a burnt disc: every colour at the white; the network's picture says green 0.75
    for y in 0..h {
        for x in 0..w {
            if ((x as f32 - 96.0).powi(2) + (y as f32 - 72.0).powi(2)).sqrt() < 30.0 {
                values[y * w + x] = 1.0;
                pic[y * w + x] = [0.84, 0.75, 0.86];
            }
        }
    }
    let taken = protect_highlights(&mut pic, &values, w, h, pattern, [1.9, 1.0, 1.8]);
    assert!(taken > 0);
    let centre = pic[72 * w + 96];
    // all burnt: the plain white at the highest ceiling once balanced (1.9 here), unbalanced back
    for c in 0..3 {
        assert!(centre[c] * [1.9, 1.0, 1.8][c] > 1.0, "{centre:?}");
    }
    // far from the disc, nothing moved
    assert_eq!(pic[5 * w + 5], [0.3; 3]);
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

/// A device of its own for the GPU tests (the high-performance card).
fn test_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::from_env().unwrap_or(desc.backends);
    let inst = wgpu::Instance::new(desc);
    let adapter = block_on(inst.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })).ok()?;
    block_on(adapter.request_device(&wgpu::DeviceDescriptor { required_limits: adapter.limits(), ..Default::default() })).ok()
}

/// The card gives what the CPU pass gives, tiled the same way (run by hand, the card free:
/// `cargo test -p gear-learnt -- --ignored`).
#[test]
#[ignore]
fn the_card_is_the_cpu_pass() {
    let net = Net::xtrans_xt5().unwrap();
    let (mosaic, inputs, _) = tile96();
    let (w, h) = (90, 84);
    let crop: Vec<f32> = (0..w * h).map(|i| mosaic[(i / w) * 96 + 3 + i % w]).collect();
    let pat: [u8; 36] = std::array::from_fn(|k| net.pattern[(k / 6) * 6 + (k % 6 + 3) % 6]);
    let (device, queue) = test_device().expect("a graphics card");
    let gpu = Gpu::new(&device, &queue, &net, 228, inputs).expect("the network on the card");
    let card = run_tiled(&net, &crop, w, h, &pat, 1, inputs, 228, 96, |t: &[f32]| gpu.tile(t)).expect("the card's pass");
    let cpu = run_tiled(&net, &crop, w, h, &pat, 1, inputs, 228, 96, |t: &[f32]| Some(tile_cpu(&net, t, 228, inputs))).unwrap();
    let d: Vec<f32> = card.iter().zip(&cpu).flat_map(|(a, b)| (0..3).map(move |c| (a[c] - b[c]).abs())).collect();
    let worst = d.iter().fold(0f32, |a, &b| a.max(b));
    let mean = d.iter().sum::<f32>() / d.len() as f32;
    eprintln!("card against CPU: worst {worst}, mean {mean}");
    assert!(worst < 1e-3 && mean < 1e-5, "worst {worst}, mean {mean}");
}

/// The time of the app's tile on the card (run by hand: `-- --ignored --nocapture`).
#[test]
#[ignore]
fn time_of_a_tile_on_the_card() {
    let net = Net::xtrans_xt5().unwrap();
    let (mosaic, inputs, _) = tile96();
    let (device, queue) = test_device().expect("a graphics card");
    let t0 = std::time::Instant::now();
    let gpu = Gpu::new(&device, &queue, &net, TILE, inputs).expect("the network on the card");
    eprintln!("set up in {:.2} s", t0.elapsed().as_secs_f64());
    let tile: Vec<f32> = (0..TILE * TILE).map(|i| mosaic[((i / TILE) % 96) * 96 + (i % TILE) % 96]).collect();
    gpu.tile(&tile).unwrap();
    let t0 = std::time::Instant::now();
    for _ in 0..3 {
        gpu.tile(&tile).unwrap();
    }
    let per = t0.elapsed().as_secs_f64() / 3.0;
    let inner = (TILE - 2 * MARGIN) as f64;
    eprintln!("{per:.3} s a tile: {:.1} s for 40 Mpx", per * 40e6 / (inner * inner));
}

/// A mosaic turned upright (EXIF 8: shown a quarter turn to the left of how the sensor lay) is
/// turned back: the picture is the one of the mosaic as it lay, turned the same way.
#[test]
fn an_upright_mosaic_is_seen_as_the_sensor_lay() {
    let net = Net::xtrans_xt5().unwrap();
    let (mosaic, inputs, _) = tile96();
    let (w, h) = (90, 84);
    let lay: Vec<f32> = (0..w * h).map(|i| mosaic[(i / w) * 96 + 3 + i % w]).collect();
    let pat: [u8; 36] = std::array::from_fn(|k| net.pattern[(k / 6) * 6 + (k % 6 + 3) % 6]);
    // upright, h wide and w high: (x, y) shows the sensor's (w - 1 - y, x)
    let up: Vec<f32> = (0..w * h).map(|i| lay[(i % h) * w + (w - 1 - i / h)]).collect();
    let up_pat: [u8; 36] = std::array::from_fn(|k| pat[(k % 6) * 6 + (w - 1 - k / 6) % 6]);
    let a = run_tiled(&net, &lay, w, h, &pat, 1, inputs, 228, 96, |t: &[f32]| Some(tile_cpu(&net, t, 228, inputs))).unwrap();
    let b = run_tiled(&net, &up, h, w, &up_pat, 8, inputs, 228, 96, |t: &[f32]| Some(tile_cpu(&net, t, 228, inputs))).unwrap();
    let mut worst = 0f32;
    for i in 0..w * h {
        for c in 0..3 {
            worst = worst.max((b[i][c] - a[(i % h) * w + (w - 1 - i / h)][c]).abs());
        }
    }
    assert!(worst < 1e-5, "{worst}");
}

/// The study's Bayer test tile (96 × 96 photosites of a GFX 50S II file at ISO 12800, from the
/// middle of the frame, red at (0, 0)), its inputs (the camera's daylight balance, the noise
/// measured in the file), and what the training's forward pass gives with these half floats.
fn bayer96() -> (Vec<f32>, Inputs, Vec<f32>) {
    let mosaic = floats(include_bytes!("../tests/data/bayer96_mosaic.f32"));
    let want = floats(include_bytes!("../tests/data/bayer96_out_sqrt.f32"));
    // bayer96.json, written by the study's export
    let inputs = Inputs { wb: [1.9476860364884858, 1.0, 1.395019983077594], a: 0.0020401044780994594, b: 2.2633415507357103e-05, strength: 1.0, grain: 0.2 };
    (mosaic, inputs, want)
}

#[test]
fn the_embedded_bayer_network_reads() {
    let net = Net::bayer().expect("the embedded network");
    assert_eq!((net.widths, net.pack, net.mid), ([64, 128, 256], 2, 4));
    assert!(net.is_bayer() && !Net::xtrans_xt5().unwrap().is_bayer());
    assert_eq!(&net.pattern[..12], &[0, 1, 0, 1, 0, 1, 1, 2, 1, 2, 1, 2]);
    let (a, b) = net.noise_at(100.0);
    assert!(a > 0.0 && b > 0.0);
}

#[test]
fn the_bayer_cpu_pass_is_the_training_s() {
    let net = Net::bayer().unwrap();
    let (mosaic, inputs, want) = bayer96();
    let got = tile_cpu(&net, &mosaic, 96, inputs);
    let plane = 96 * 96;
    let (mut worst, mut sum) = (0f32, 0f64);
    for p in 0..plane {
        for c in 0..3 {
            let d = (got[c * plane + p] - want[p * 3 + c]).abs();
            worst = worst.max(d);
            sum += d as f64;
        }
    }
    let mean = sum / (3 * plane) as f64;
    assert!(worst < 2e-4 && mean < 2e-5, "worst {worst}, mean {mean}");
}

/// Each of the four 2 × 2 layouts, turned and cropped any way, is brought onto the network's.
#[test]
fn every_bayer_layout_is_found() {
    let net = Net::bayer().unwrap();
    for b in [gear_demosaic::Bayer::RGGB, gear_demosaic::Bayer::BGGR, gear_demosaic::Bayer::GRBG, gear_demosaic::Bayer::GBRG] {
        let seen: [u8; 36] = std::array::from_fn(|k| b.color(k % 6, k / 6) as u8);
        for orientation in 1..=8 {
            let (w, h) = (64, 46);
            let f = Frame::find_turned(&seen, w, h, &net.pattern, orientation).expect("a frame");
            let (tw, th) = f.size(w, h);
            for y in 0..12.min(th - f.dy) {
                for x in 0..12.min(tw - f.dx) {
                    let (sx, sy) = f.source(x + f.dx, y + f.dy, w, h);
                    assert_eq!(b.color(sx, sy) as u8, net.pattern[(y % 6) * 6 + x % 6], "{b:?} {orientation}");
                }
            }
        }
    }
}

/// The Bayer network tiled: the tiles join as the X-Trans one's.
#[test]
fn bayer_tiles_join() {
    let net = Net::bayer().unwrap();
    let (mosaic, inputs, _) = bayer96();
    // 90 x 84 from (1, 0): green at (0, 0), sides not multiples of 4
    let (w, h) = (90, 84);
    let crop: Vec<f32> = (0..w * h).map(|i| mosaic[(i / w) * 96 + 1 + i % w]).collect();
    let pat: [u8; 36] = std::array::from_fn(|k| net.pattern[(k / 6) * 6 + (k % 6 + 1) % 6]);
    let one = run_tiled(&net, &crop, w, h, &pat, 1, inputs, 504, 192, |t: &[f32]| Some(tile_cpu(&net, t, 504, inputs))).unwrap();
    let many = run_tiled(&net, &crop, w, h, &pat, 1, inputs, 240, 96, |t: &[f32]| Some(tile_cpu(&net, t, 240, inputs))).unwrap();
    let worst = one.iter().zip(&many).flat_map(|(a, b)| (0..3).map(move |c| (a[c] - b[c]).abs())).fold(0f32, f32::max);
    assert!(worst < 1e-5, "{worst}");
}

/// The Bayer network on the card gives what the CPU pass gives (run by hand, the card free).
#[test]
#[ignore]
fn the_card_is_the_cpu_pass_bayer() {
    let net = Net::bayer().unwrap();
    let (mosaic, inputs, _) = bayer96();
    let (w, h) = (90, 84);
    let crop: Vec<f32> = (0..w * h).map(|i| mosaic[(i / w) * 96 + 1 + i % w]).collect();
    let pat: [u8; 36] = std::array::from_fn(|k| net.pattern[(k / 6) * 6 + (k % 6 + 1) % 6]);
    let (device, queue) = test_device().expect("a graphics card");
    let gpu = Gpu::new(&device, &queue, &net, 240, inputs).expect("the network on the card");
    let card = run_tiled(&net, &crop, w, h, &pat, 1, inputs, 240, 96, |t: &[f32]| gpu.tile(t)).expect("the card's pass");
    let cpu = run_tiled(&net, &crop, w, h, &pat, 1, inputs, 240, 96, |t: &[f32]| Some(tile_cpu(&net, t, 240, inputs))).unwrap();
    let d: Vec<f32> = card.iter().zip(&cpu).flat_map(|(a, b)| (0..3).map(move |c| (a[c] - b[c]).abs())).collect();
    let worst = d.iter().fold(0f32, |a, &b| a.max(b));
    let mean = d.iter().sum::<f32>() / d.len() as f32;
    eprintln!("card against CPU (Bayer): worst {worst}, mean {mean}");
    assert!(worst < 1e-3 && mean < 1e-5, "worst {worst}, mean {mean}");
}

/// The time of the app's Bayer tile on the card, and the side the card takes (by hand:
/// `-- --ignored --nocapture`).
#[test]
#[ignore]
fn time_of_a_bayer_tile_on_the_card() {
    let net = Net::bayer().unwrap();
    let (mosaic, inputs, _) = bayer96();
    let (device, queue) = test_device().expect("a graphics card");
    let gpu = Gpu::fitting(&device, &queue, &net, inputs).expect("the network on the card");
    let side = gpu.side();
    let tile: Vec<f32> = (0..side * side).map(|i| mosaic[((i / side) % 96) * 96 + (i % side) % 96]).collect();
    gpu.tile(&tile).unwrap();
    let t0 = std::time::Instant::now();
    for _ in 0..3 {
        gpu.tile(&tile).unwrap();
    }
    let per = t0.elapsed().as_secs_f64() / 3.0;
    let inner = (side - 2 * MARGIN) as f64;
    eprintln!("side {side}: {per:.3} s a tile, {:.1} s for 50 Mpx", per * 50e6 / (inner * inner));
}

/// The Bayer protection: a burnt disc takes the classical path's white, the rest stays.
#[test]
fn only_burnt_places_are_protected_bayer() {
    let pattern = gear_demosaic::Bayer::RGGB;
    let (w, h) = (192, 144);
    let mut values = vec![0.3f32; w * h];
    let mut pic = vec![[0.3f32; 3]; w * h];
    assert_eq!(protect_highlights_bayer(&mut pic, &values, w, h, pattern, [1.9, 1.0, 1.4]), 0);
    for y in 0..h {
        for x in 0..w {
            if ((x as f32 - 96.0).powi(2) + (y as f32 - 72.0).powi(2)).sqrt() < 30.0 {
                values[y * w + x] = 1.0;
                pic[y * w + x] = [0.84, 0.75, 0.86];
            }
        }
    }
    assert!(protect_highlights_bayer(&mut pic, &values, w, h, pattern, [1.9, 1.0, 1.4]) > 0);
    let centre = pic[72 * w + 96];
    for c in 0..3 {
        assert!(centre[c] * [1.9, 1.0, 1.4][c] > 1.0, "{centre:?}");
    }
    assert_eq!(pic[5 * w + 5], [0.3; 3]);
}
