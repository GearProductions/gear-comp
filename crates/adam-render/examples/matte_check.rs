//! matte_check: the Matte node on the GPU against its reference: a known matte (smaller than
//! the image, so it is resized bilinearly) read from its file, through every output, choke,
//! softness and invert, then the overlay shown while clicks are edited, then the edges refined
//! by colour, and the premultiplied output decontaminated.
use adam_engine::{Engine, MatteObject, MatteParams, NodeKind, RGBA};

const W: u32 = 600;
const H: u32 = 400;

fn h(v: f32) -> f32 {
    half::f16::from_f32(v).to_f32()
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Share of b rather than a in c (projection, 0..1) and the distance from c to that mix.
fn mix_of(c: [f32; 3], a: [f32; 3], b: [f32; 3]) -> (f32, f32) {
    let d = [0, 1, 2].map(|k| b[k] - a[k]);
    let dd: f32 = d.iter().map(|v| v * v).sum();
    let t = ([0, 1, 2].map(|k| (c[k] - a[k]) * d[k]).iter().sum::<f32>() / dd.max(1e-8)).clamp(0.0, 1.0);
    (t, [0, 1, 2].map(|k| c[k] - a[k] - t * d[k]).iter().map(|v| v * v).sum::<f32>().sqrt())
}

/// The kernel's colour rule (as adam_matte::image::colour_share): the object's share and trust
/// from the object's four colours and the rest's four.
fn colour_share(c: [f32; 3], col: &[[f32; 3]; 8]) -> (f32, f32) {
    let clip = |a: f32| ((a - 0.04) / 0.92).clamp(0.0, 1.0);
    let (mut best, mut best_res, mut span) = ((0.0, 0.0), f32::MAX, 0f32);
    for s in &col[..4] {
        for o in &col[4..] {
            let dd: f32 = [0, 1, 2].map(|k| (s[k] - o[k]).powi(2)).iter().sum();
            span = span.max(dd.sqrt());
            let (a, _) = mix_of(c, *o, *s);
            // past either end too, up to a segment (image::to_line)
            let d = [0, 1, 2].map(|k| s[k] - o[k]);
            let t = ([0, 1, 2].map(|k| (c[k] - o[k]) * d[k]).iter().sum::<f32>() / dd.max(1e-8)).clamp(-1.0, 2.0);
            let res = [0, 1, 2].map(|k| c[k] - o[k] - t * d[k]).iter().map(|v| v * v).sum::<f32>().sqrt();
            if res < best_res {
                let ss: f32 = s.iter().map(|v| v * v).sum();
                let oo: f32 = o.iter().map(|v| v * v).sum();
                let trust = smoothstep(0.005, 0.03, dd / (ss + oo + 1e-4)) * (1.0 - smoothstep(0.15, 0.4, res / dd.sqrt().max(1e-4)));
                (best, best_res) = ((clip(a), trust), res);
            }
        }
    }
    for (side, share) in [(0, 1.0), (4, 0.0)] {
        for a in 0..4 {
            for b in a + 1..4 {
                let res = mix_of(c, col[side + a], col[side + b]).1;
                if res < best_res * 1.2 {
                    (best, best_res) = ((share, 1.0 - smoothstep(0.15, 0.4, res / span.max(1e-4))), res);
                }
            }
        }
    }
    best
}

/// The object's colour minus the rest's of the mix (or its line, up to a segment past either
/// end) nearest c, and the object's colour (as the kernel's matte_pair).
fn pair(c: [f32; 3], col: &[[f32; 3]; 8]) -> ([f32; 3], [f32; 3]) {
    let mut best = ([0f32; 3], [0f32; 3]);
    let mut best_res = f32::MAX;
    for s in &col[..4] {
        for o in &col[4..] {
            let d = [0, 1, 2].map(|k| s[k] - o[k]);
            let dd: f32 = d.iter().map(|v| v * v).sum();
            let t = ([0, 1, 2].map(|k| (c[k] - o[k]) * d[k]).iter().sum::<f32>() / dd.max(1e-8)).clamp(-1.0, 2.0);
            let res = [0, 1, 2].map(|k| c[k] - o[k] - t * d[k]).iter().map(|v| v * v).sum::<f32>().sqrt();
            if res < best_res {
                (best, best_res) = ((d, *s), res);
            }
        }
    }
    best
}

/// The colour at (x, y) averaged over 3 × 3 pixels within its tile (as the kernel).
fn avg3(src: &[[f32; 4]], x: u32, y: u32) -> [f32; 3] {
    const TILE: u32 = 256;
    let (x0, y0) = ((x / TILE) * TILE, (y / TILE) * TILE);
    let (x1, y1) = ((x0 + TILE).min(W) - 1, (y0 + TILE).min(H) - 1);
    let mut c = [0f32; 3];
    for q in 0..9u32 {
        let xx = (x as i32 + (q % 3) as i32 - 1).clamp(x0 as i32, x1 as i32) as u32;
        let yy = (y as i32 + (q / 3) as i32 - 1).clamp(y0 as i32, y1 as i32) as u32;
        let p = src[(yy * W + xx) as usize];
        for k in 0..3 {
            c[k] += p[k] / 9.0;
        }
    }
    c
}

/// The model's matte firmed up by the refinement amount (as the kernel, outside the zone).
fn firm(m: f32, amount: f32) -> f32 {
    m + (smoothstep(0.3, 0.7, m) - m) * amount
}

fn pixels(e: &mut Engine, n: usize) -> Vec<[f32; 4]> {
    e.graph.rehash(&e.sources);
    e.read_pixels(n, RGBA, 0, 0, W as i32, H as i32).2
}

fn main() -> anyhow::Result<()> {
    let (mut e, _, _) = adam_render::headless_engine(2000)?;
    e.sources.push(adam_engine::Source::synthetic(W, H));
    let rd = e.graph.add("Read", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
    let src = pixels(&mut e, rd);
    // a disc with a soft edge and a ramp, at 150 × 100
    let (mw, mh) = (150usize, 100usize);
    let matte: Vec<f32> = (0..mw * mh)
        .map(|i| {
            let (x, y) = ((i % mw) as f32, (i / mw) as f32);
            let d = ((x - 60.0).powi(2) + (y - 50.0).powi(2)).sqrt();
            ((30.0 - d) / 8.0).clamp(0.0, 1.0).max(if x > 120.0 { (y / 100.0).clamp(0.0, 1.0) } else { 0.0 })
        })
        .collect();
    let path = std::env::temp_dir().join(format!("matte_check_{}.gcmatte", std::process::id()));
    let frame = e.graph.frame;
    e.mattes.set(&path, frame, mw as u32, mh as u32, &matte, None);
    // the values as stored (half floats)
    let (_, _, stored) = e.mattes.alpha(&path, frame).expect("matte stored");
    let at = |x: i32, y: i32| stored[(y.clamp(0, mh as i32 - 1) as usize) * mw + x.clamp(0, mw as i32 - 1) as usize];
    let sample = |px: u32, py: u32| {
        let u = (px as f32 + 0.5) / W as f32 * mw as f32 - 0.5;
        let v = (py as f32 + 0.5) / H as f32 * mh as f32 - 0.5;
        let (x0, y0) = (u.floor() as i32, v.floor() as i32);
        let (fx, fy) = (u - x0 as f32, v - y0 as f32);
        let top = at(x0, y0) + (at(x0 + 1, y0) - at(x0, y0)) * fx;
        let bot = at(x0, y0 + 1) + (at(x0 + 1, y0 + 1) - at(x0, y0 + 1)) * fx;
        top + (bot - top) * fy
    };
    let mut fails = 0;
    // one object: output, choke, softness, invert
    let cases = [(0, 0.0, 1.0, false), (1, 0.0, 1.0, false), (2, 0.0, 1.0, false), (1, 0.4, 0.3, false), (2, -0.5, 0.0, true)];
    for (k, (output, choke, softness, invert)) in cases.into_iter().enumerate() {
        let ob = MatteObject { file: path.display().to_string(), choke, softness, edges: 0.0, ..Default::default() };
        let mp = MatteParams { output, invert, objects: vec![ob.clone()], ..Default::default() };
        let apply = |a: f32| if invert { 1.0 - ob.apply(a) } else { ob.apply(a) };
        let n = e.graph.add("M", NodeKind::Matte(Box::new(mp.clone())), vec![Some(rd)], [0.0, 0.0]);
        for overlay in [false, true] {
            if overlay && k > 0 {
                continue;
            }
            e.graph.matte_overlay = overlay.then_some(n);
            let got = pixels(&mut e, n);
            let mut worst = 0f32;
            for py in 0..H {
                for px in 0..W {
                    let i = (py * W + px) as usize;
                    let s = src[i];
                    let m = apply(sample(px, py));
                    let want = if overlay {
                        let t = [1.0, 0.2, 0.15];
                        [0, 1, 2].map(|c| s[c] * 0.3 + (s[c] + (t[c] - s[c]) * 0.35 - s[c] * 0.3) * m).into_iter().chain([s[3]]).collect::<Vec<_>>()
                    } else {
                        match mp.output {
                            0 => vec![s[0], s[1], s[2], m],
                            1 => vec![s[0] * m, s[1] * m, s[2] * m, m],
                            _ => vec![m; 4],
                        }
                    };
                    for c in 0..4 {
                        worst = worst.max((got[i][c] - h(want[c])).abs() / want[c].abs().max(1.0));
                    }
                }
            }
            // hard edges (softness 0) may flip a pixel sitting exactly on the threshold
            let tol = if softness < 0.01 { 1.0 } else { 4e-3 };
            let bad_hard = if softness < 0.01 {
                (0..(W * H) as usize).filter(|&i| (got[i][3] - h(apply(sample(i as u32 % W, i as u32 / W)))).abs() > 1e-3).count()
            } else {
                0
            };
            let ok = worst <= tol && bad_hard <= (W * H) as usize / 500;
            fails += (!ok) as usize;
            let name = format!("output {} choke {} soft {} inv {}{}", mp.output, choke, softness, invert, if overlay { " overlay" } else { "" });
            let edge = if softness < 0.01 { format!(", {bad_hard} pixels at the threshold") } else { String::new() };
            println!("Matte {k} {name:<40} {} (max difference {worst:.5}{edge})", if ok { "OK" } else { "DIFFERS" });
        }
    }
    e.graph.matte_overlay = None;
    // edges refined by colour: constant colours (the object's four, the rest's four), mixed
    // everywhere: the zone is the object's reach; there the pixel's share of the object's colour
    // takes over, elsewhere the matte is firmed up
    let (cw, ch) = (10u32, 7u32);
    // taken from the image itself, so that parts of it are mixes of them
    let cols = [(10, 10), (300, 200), (10, 10), (300, 200), (550, 50), (100, 350), (550, 50), (100, 350)].map(|(x, y): (usize, usize)| {
        let c = src[y * W as usize + x];
        [c[0], c[1], c[2]]
    });
    let colours: Vec<f32> = (0..cw * ch).flat_map(|_| cols.iter().flatten().copied()).collect();
    let mixed = vec![1.0f32; mw * mh];
    let rpath = std::env::temp_dir().join(format!("matte_check_r_{}.gcmatte", std::process::id()));
    e.mattes.set(&rpath, frame, mw as u32, mh as u32, &matte, Some(&adam_engine::EdgeMaps { cw, ch, colours: &colours, mixed: &mixed }));
    let ob = MatteObject { edges: 0.8, reach: 0.1, file: rpath.display().to_string(), ..Default::default() };
    let mp = MatteParams { output: 2, objects: vec![ob.clone()], ..Default::default() };
    let band = adam_engine::matte::zone(&stored, &mixed, mw, mh, (0.1f32 * mw as f32).round() as usize);
    let bat = |x: i32, y: i32| h(band[(y.clamp(0, mh as i32 - 1) as usize) * mw + x.clamp(0, mw as i32 - 1) as usize]);
    let n = e.graph.add("M", NodeKind::Matte(Box::new(mp.clone())), vec![Some(rd)], [0.0, 0.0]);
    let got = pixels(&mut e, n);
    let cols = cols.map(|c| c.map(h));
    let (mut worst, mut refined, mut ties) = (0f32, 0usize, 0usize);
    for py in 0..H {
        for px in 0..W {
            let i = (py * W + px) as usize;
            let u = (px as f32 + 0.5) / W as f32 * mw as f32 - 0.5;
            let v = (py as f32 + 0.5) / H as f32 * mh as f32 - 0.5;
            let (x0, y0) = (u.floor() as i32, v.floor() as i32);
            let (fx, fy) = (u - x0 as f32, v - y0 as f32);
            let top = bat(x0, y0) + (bat(x0 + 1, y0) - bat(x0, y0)) * fx;
            let bot = bat(x0, y0 + 1) + (bat(x0 + 1, y0 + 1) - bat(x0, y0 + 1)) * fx;
            let edge = top + (bot - top) * fy;
            let (a, trust) = colour_share(avg3(&src, px, py), &cols);
            let m0 = firm(ob.apply(sample(px, py)), ob.edges);
            let k = edge * trust * ob.edges;
            refined += (k > 0.1) as usize;
            let diff = (got[i][3] - h(m0 + (a - m0) * k)).abs();
            // a pixel halfway between two mixes of colours may take the other one
            if diff > 4e-3 {
                ties += 1;
            } else {
                worst = worst.max(diff);
            }
        }
    }
    let ok = worst <= 4e-3 && ties <= (W * H) as usize / 2000 && refined > (W * H) as usize / 50;
    fails += (!ok) as usize;
    println!("Matte refined edges (edges 0.8, reach 0.1)             {} (max difference {worst:.5}, {refined} pixels refined, {ties} between two mixes)", if ok { "OK" } else { "DIFFERS" });
    // premultiplied, decontaminated: the edges' colours without the rest's part, c + (1 - a) ×
    // (object - rest) of the mix nearest the pixel's colour, a the object's share by colour
    // where it can be trusted, else the matte; only where the matte has some of the object
    for output in [1u32, 0] {
        let mut mp_d = mp.clone();
        mp_d.output = output;
        mp_d.decontaminate_alpha = 1.0;
        let nd = e.graph.add("M", NodeKind::Matte(Box::new(mp_d)), vec![Some(rd)], [0.0, 0.0]);
        let got_d = pixels(&mut e, nd);
        let (mut worst, mut moved, mut ties) = (0f32, 0usize, 0usize);
        for py in 0..H {
            for px in 0..W {
                let i = (py * W + px) as usize;
                let c = avg3(&src, px, py);
                let (so, kept) = pair(c, &cols);
                let m = got[i][3];
                let (a, trust) = colour_share(c, &cols);
                let share = m + (a - m) * trust;
                let amount = (m * 20.0).clamp(0.0, 1.0);
                let rgb = [0, 1, 2].map(|k| (src[i][k] + (1.0 - share) * so[k] * amount).clamp(src[i][k].min(kept[k]), src[i][k].max(kept[k])));
                let want = if output == 1 { rgb.map(|v| v * m) } else { rgb };
                moved += ((1.0 - share) * so.iter().map(|v| v.abs()).sum::<f32>() > 0.05 && m > 0.05) as usize;
                let diff = (0..3).map(|k| (got_d[i][k] - h(want[k])).abs() / want[k].abs().max(1.0)).fold(0f32, f32::max);
                if diff > 4e-3 {
                    ties += 1;
                } else {
                    worst = worst.max(diff);
                }
            }
        }
        let ok = worst <= 4e-3 && ties <= (W * H) as usize / 2000 && moved > (W * H) as usize / 100;
        fails += (!ok) as usize;
        let name = if output == 1 { "premultiplied" } else { "alpha        " };
        println!("Matte {name} decontaminated                     {} (max difference {worst:.5}, {moved} pixels corrected, {ties} between two mixes)", if ok { "OK" } else { "DIFFERS" });
    }
    // the brush, band off: a stroke adds where the matte is 0, one removes at the disc's centre,
    // one refines away from the edge (there the colours decide alone)
    let dot = |add: bool, x: f32, y: f32| adam_engine::Stroke { add, radius: 30.0, hardness: 1.0, opacity: 1.0, flow: 1.0, spacing: 0.25, points: vec![[x, y]] };
    let paint = vec![
        adam_engine::MatteStroke { refine: false, stroke: dot(true, 420.0, 300.0) },
        adam_engine::MatteStroke { refine: false, stroke: dot(false, 240.0, 200.0) },
        adam_engine::MatteStroke { refine: true, stroke: dot(true, 15.0, 15.0) },
    ];
    let ob = MatteObject { edges: 0.0, file: rpath.display().to_string(), ..Default::default() };
    let mp = MatteParams { output: 2, objects: vec![ob], paint: [(frame, paint)].into_iter().collect(), ..Default::default() };
    let n = e.graph.add("M", NodeKind::Matte(Box::new(mp)), vec![Some(rd)], [0.0, 0.0]);
    let got = pixels(&mut e, n);
    let at = |x: usize, y: usize| got[y * W as usize + x][3];
    // (10, 10) is where the object's first colour was taken: the colours make it the object
    let (want, trust) = colour_share(avg3(&src, 10, 10), &cols);
    let checks = [("add", at(420, 300), 1.0), ("remove", at(240, 200), 0.0), ("refine", at(10, 10), want * trust), ("off brush", at(200, 20), 0.0)];
    for (name, g, w) in checks {
        let ok = (g - w).abs() <= 4e-3;
        fails += (!ok) as usize;
        println!("Matte brush   {name:<12} {} (got {g:.4}, expected {w:.4})", if ok { "OK" } else { "DIFFERS" });
    }
    // two objects: the node's matte is their union, each with its own settings (the second
    // grown, its matte the first's mirrored left to right)
    let mirrored: Vec<f32> = (0..mw * mh).map(|i| matte[(i / mw) * mw + mw - 1 - i % mw]).collect();
    let mpath = std::env::temp_dir().join(format!("matte_check_m_{}.gcmatte", std::process::id()));
    e.mattes.set(&mpath, frame, mw as u32, mh as u32, &mirrored, None);
    let (_, _, stored2) = e.mattes.alpha(&mpath, frame).expect("second matte stored");
    let a = MatteObject { id: 0, file: path.display().to_string(), edges: 0.0, ..Default::default() };
    let b = MatteObject { id: 1, file: mpath.display().to_string(), choke: 0.5, softness: 0.4, edges: 0.0, ..Default::default() };
    let mp = MatteParams { output: 2, objects: vec![a.clone(), b.clone()], ..Default::default() };
    let n = e.graph.add("M", NodeKind::Matte(Box::new(mp)), vec![Some(rd)], [0.0, 0.0]);
    let got = pixels(&mut e, n);
    let at2 = |x: i32, y: i32| stored2[(y.clamp(0, mh as i32 - 1) as usize) * mw + x.clamp(0, mw as i32 - 1) as usize];
    let mut worst = 0f32;
    for py in 0..H {
        for px in 0..W {
            let u = (px as f32 + 0.5) / W as f32 * mw as f32 - 0.5;
            let v = (py as f32 + 0.5) / H as f32 * mh as f32 - 0.5;
            let (x0, y0) = (u.floor() as i32, v.floor() as i32);
            let (fx, fy) = (u - x0 as f32, v - y0 as f32);
            let top = at2(x0, y0) + (at2(x0 + 1, y0) - at2(x0, y0)) * fx;
            let bot = at2(x0, y0 + 1) + (at2(x0 + 1, y0 + 1) - at2(x0, y0 + 1)) * fx;
            let want = a.apply(sample(px, py)).max(b.apply(top + (bot - top) * fy));
            worst = worst.max((got[(py * W + px) as usize][3] - h(want)).abs());
        }
    }
    let ok = worst <= 4e-3;
    fails += (!ok) as usize;
    println!("Matte two objects (union, own settings)               {} (max difference {worst:.5})", if ok { "OK" } else { "DIFFERS" });
    std::fs::remove_file(&mpath).ok();
    std::fs::remove_file(&rpath).ok();
    std::fs::remove_file(&path).ok();
    if fails > 0 {
        anyhow::bail!("{fails} difference(s)");
    }
    println!("everything conforms");
    Ok(())
}
