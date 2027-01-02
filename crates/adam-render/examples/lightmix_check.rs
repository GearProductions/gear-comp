//! lightmix_check: the Light Mix against the recompose of the same render.
//! - every light on, white, 0 EV = the recompose (rgb), alpha = the beauty's;
//! - one light at +1 EV: the mix grows by exactly that pass; red tint, off, solo, compare;
//! - "all passes": each light pass × its gain (off: black), the aggregates summed again, rgba
//!   = the sum of the relit passes, the other layers and compare as they came;
//! - the same at a reduced level (zoomed-out view) and in exact export.
//! usage: lightmix_check <render.exr> (or GEAR_COMP_TEST_SHOT)
use adam_core::{level_size, tile_grid, TileCoord, TILE};
use adam_engine::{Engine, HardShuffleParams, LightMixParams, NodeKind, Source, RGBA};

/// rgba of a node at `level`, tile row by tile row (small pool).
fn grab(e: &mut Engine, node: usize, level: u32) -> (Vec<f32>, u32, u32) {
    let (w0, h0) = e.graph.size(node, &e.sources);
    let (w, h) = level_size(w0, h0, level);
    let (gx, gy) = tile_grid(w, h);
    let mut img = vec![0f32; (w * h * 4) as usize];
    let t = TILE as usize;
    for ty in 0..gy {
        let tiles: Vec<TileCoord> = (0..gx).map(|tx| TileCoord { tx, ty }).collect();
        e.begin_frame();
        let refs = e.eval(node, RGBA, level, &tiles);
        e.end_frame();
        for (tc, words) in tiles.iter().zip(e.read_tiles_half(&refs)) {
            let (x0, y0) = (tc.tx as usize * t, tc.ty as usize * t);
            for py in 0..(h as usize - y0).min(t) {
                for px in 0..(w as usize - x0).min(t) {
                    let i = (py * t + px) * 2;
                    let o = ((y0 + py) * w as usize + x0 + px) * 4;
                    for (k, s) in [(0, 0), (1, 16)] {
                        img[o + k] = half::f16::from_bits((words[i] >> s) as u16).to_f32();
                        img[o + 2 + k] = half::f16::from_bits((words[i + 1] >> s) as u16).to_f32();
                    }
                }
            }
        }
    }
    (img, w, h)
}

/// Share of the values (channels in `chans`) where `got` differs from `want` beyond a few half
/// roundings, and the largest difference. `skip`: values left out (per pixel, per channel).
fn compare_skip(got: &[f32], want: &[f32], chans: &[usize], skip: Option<&[[bool; 3]]>) -> (f64, f32, f64) {
    let (mut bad, mut n, mut worst, mut sum) = (0usize, 0usize, 0f32, 0f64);
    for (q, (g, w)) in got.chunks(4).zip(want.chunks(4)).enumerate() {
        for &c in chans {
            if c < 3 && skip.is_some_and(|s| s[q][c]) {
                continue;
            }
            let d = (g[c] - w[c]).abs();
            n += 1;
            sum += d as f64;
            if !(d <= 4e-3 * g[c].abs().max(w[c].abs()) + 2e-4) {
                bad += 1;
            }
            if d.is_finite() {
                worst = worst.max(d);
            } else {
                worst = f32::INFINITY;
            }
        }
    }
    (bad as f64 / n.max(1) as f64, worst, sum / n.max(1) as f64)
}

fn compare(got: &[f32], want: &[f32], chans: &[usize]) -> (f64, f32, f64) {
    compare_skip(got, want, chans, None)
}

fn main() -> anyhow::Result<()> {
    let Some(path) = std::env::args().nth(1).or_else(|| std::env::var("GEAR_COMP_TEST_SHOT").ok()) else {
        eprintln!("usage: lightmix_check <render.exr> (or GEAR_COMP_TEST_SHOT)");
        std::process::exit(2);
    };
    let (mut e, _, gpu) = adam_render::headless_engine(2000)?;
    e.sources.push(Source::open_exr(std::path::Path::new(&path), None)?);
    e.set_frame(1);
    let read = e.graph.add("Read1", NodeKind::read(0, ""), vec![], [0.0, 0.0]);
    let layers = e.graph.layers(read, &e.sources);
    let (rec, lobes, extras) = e.graph.build_recompose(read, &layers).ok_or_else(|| anyhow::anyhow!("no lobe to recompose"))?;
    // the sum of the passes, as the Light Mix sums them (not the denoised beauty kept)
    for id in e.graph.ids().collect::<Vec<_>>() {
        if let Some(NodeKind::Switch(sp)) = e.graph.get_mut(id).filter(|n| n.name.starts_with("keep_denoise")).map(|n| &mut n.kind) {
            sp.which = 0.0;
        }
    }
    let mix = e.graph.add_light_mix(read, &layers).ok_or_else(|| anyhow::anyhow!("no light pass"))?;
    let NodeKind::LightMix(base) = e.graph.get(mix).unwrap().kind.clone() else { unreachable!() };
    let names: Vec<&str> = base.lights.iter().map(|l| l.layer.as_str()).collect();
    println!("GPU {gpu}\nrecompose: lobes {lobes:?} + {extras:?}\nlight mix: {names:?}");
    let (w, h) = e.graph.size(read, &e.sources);
    println!("image {w}x{h}");
    let variant = |e: &mut Engine, f: &dyn Fn(&mut LightMixParams)| {
        let mut p = base.clone();
        f(&mut p);
        let id = e.graph.add("LightMixVar", NodeKind::LightMix(p), vec![Some(read)], [0.0, 0.0]);
        e.graph.rehash(&e.sources);
        id
    };
    let pass = |e: &mut Engine, layer: &str| {
        let id = e.graph.add(layer, NodeKind::Shuffle { layer: layer.into() }, vec![Some(read)], [0.0, 0.0]);
        e.graph.rehash(&e.sources);
        id
    };
    let k = names.iter().position(|n| *n == "diffuse_direct").unwrap_or(0);
    let key = names[k].to_string();
    let plus1 = variant(&mut e, &|p| p.lights[k].exposure_ev = 1.0);
    let red = variant(&mut e, &|p| p.lights[k].color = [1.0, 0.0, 0.0]);
    let off = variant(&mut e, &|p| p.lights[k].enabled = false);
    let solo = variant(&mut e, &|p| p.lights[k].solo = true);
    let cmp = variant(&mut e, &|p| p.compare = true);
    let sh = pass(&mut e, &key);
    // "all passes": the key light at +1 EV, another one off. A render without aggregate
    // passes gets a `diffuse` and a `direct` (their content does not matter: only their alpha
    // stays, the rgb is summed again from the relit parts)
    let missing: Vec<&str> = ["diffuse", "direct"].into_iter().filter(|n| !layers.iter().any(|l| l.name == *n)).collect();
    let all_in = match missing.as_slice() {
        [] => read,
        m => {
            let hp = HardShuffleParams { in1: key.clone(), out1: m[0].into(), in2: key.clone(), in2_src: 0, out2: m.get(1).map(|s| s.to_string()).unwrap_or_default(), ..Default::default() };
            e.graph.add("Aggregates", NodeKind::HardShuffle(Box::new(hp)), vec![Some(read)], [0.0, 0.0])
        }
    };
    let layers = e.graph.layers(all_in, &e.sources);
    let mix_on = |e: &mut Engine, f: &dyn Fn(&mut LightMixParams)| {
        let mut p = base.clone();
        p.all_passes = true;
        f(&mut p);
        let id = e.graph.add("LightMixAll", NodeKind::LightMix(p), vec![Some(all_in)], [0.0, 0.0]);
        e.graph.rehash(&e.sources);
        id
    };
    let j = (k + 1) % names.len();
    let all = mix_on(&mut e, &|p| {
        p.lights[k].exposure_ev = 1.0;
        p.lights[j].enabled = false;
    });
    let all_cmp = mix_on(&mut e, &|p| {
        p.compare = true;
        p.lights[k].exposure_ev = 1.0;
    });
    let NodeKind::LightMix(all_p) = e.graph.get(all).unwrap().kind.clone() else { unreachable!() };
    let of = |e: &mut Engine, node: usize, layer: &str| {
        let id = e.graph.add(layer, NodeKind::Shuffle { layer: layer.into() }, vec![Some(node)], [0.0, 0.0]);
        e.graph.rehash(&e.sources);
        id
    };
    let all_passes: Vec<(String, usize, usize)> = names.iter().map(|n| (n.to_string(), of(&mut e, all, n), of(&mut e, all_in, n))).collect();
    // aggregates of the render (a combined lobe, direct / indirect) and a layer that is no light
    let aggregates: Vec<(String, usize, Vec<String>)> = layers
        .iter()
        .filter(|l| !names.contains(&l.name.as_str()) && l.name != RGBA)
        .filter_map(|l| all_p.parts(&l.name).map(|v| (l.name.clone(), v.iter().map(|s| s.to_string()).collect::<Vec<_>>())))
        .map(|(n, v)| (n.clone(), of(&mut e, all, &n), v))
        .collect();
    let other = layers.iter().map(|l| l.name.clone()).find(|n| n != RGBA && !names.contains(&n.as_str()) && all_p.parts(n).is_none());
    let other_ids = other.as_ref().map(|n| (n.clone(), of(&mut e, all, n), of(&mut e, all_in, n)));
    let key_rgba_only = of(&mut e, plus1, &key);
    let key_cmp = of(&mut e, all_cmp, &key);
    let albedos: std::collections::HashMap<&str, usize> = lobes.iter().map(|l| (l.as_str(), pass(&mut e, &format!("{l}_albedo")))).collect();
    e.graph.rehash(&e.sources);

    let mut fails = 0;
    let mut check = |name: &str, (bad, worst, mean): (f64, f32, f64)| {
        let ok = bad < 1e-4;
        fails += (!ok) as usize;
        println!("{name:<58} {} (beyond tolerance {:.5} %, max diff {worst:.5}, mean {mean:.2e})", if ok { "OK" } else { "MISMATCH" }, bad * 100.0);
    };
    for (level, exact) in [(0u32, true), (0, false), (2, false)] {
        e.exact = exact;
        e.graph.rehash(&e.sources);
        println!("--- level {level}{}", if exact { ", exact export" } else { "" });
        let (m, _, _) = grab(&mut e, mix, level);
        let (r, _, _) = grab(&mut e, rec, level);
        let (beauty, _, _) = grab(&mut e, read, level);
        let (p, _, _) = grab(&mut e, sh, level);
        // where a lobe's albedo is ~0 (≤ 1e-4) the recompose's Light / Lobe × drop that lobe's
        // light (light ÷ albedo, then × albedo): those values are compared apart
        let mut skip = vec![[false; 3]; m.len() / 4];
        for l in &lobes {
            let (al, _, _) = grab(&mut e, albedos[l.as_str()], level);
            for (q, a) in al.chunks(4).enumerate() {
                for c in 0..3 {
                    skip[q][c] |= a[c] <= 1e-4;
                }
            }
        }
        let n_skip: usize = skip.iter().map(|s| s.iter().filter(|&&b| b).count()).sum();
        check("all lights at 0 EV, white = recompose (rgb, albedo > 1e-4)", compare_skip(&m, &r, &[0, 1, 2], Some(&skip)));
        let (bad, worst, mean) = compare(&m, &r, &[0, 1, 2]);
        println!(
            "(info) the same everywhere, {:.4} % of the values under a ~0 albedo: beyond tolerance {:.5} %, max diff {worst:.5}, mean {mean:.2e}",
            n_skip as f64 * 100.0 / (skip.len() * 3) as f64,
            bad * 100.0
        );
        check("alpha = the beauty's", compare(&m, &beauty, &[3]));
        // expected images from the base mix and the pass itself
        let with = |f: &dyn Fn(f32, f32, usize) -> f32| -> Vec<f32> { m.chunks(4).zip(p.chunks(4)).flat_map(|(a, b)| [f(a[0], b[0], 0), f(a[1], b[1], 1), f(a[2], b[2], 2), a[3]]).collect() };
        let (x, _, _) = grab(&mut e, plus1, level);
        check(&format!("{key} at +1 EV: its contribution doubles"), compare(&x, &with(&|a, b, _| a + b), &[0, 1, 2, 3]));
        let (x, _, _) = grab(&mut e, red, level);
        check(&format!("{key} tinted red: green and blue lose it"), compare(&x, &with(&|a, b, c| if c == 0 { a } else { a - b }), &[0, 1, 2]));
        let (x, _, _) = grab(&mut e, off, level);
        check(&format!("{key} off: contributes nothing"), compare(&x, &with(&|a, b, _| a - b), &[0, 1, 2]));
        let (x, _, _) = grab(&mut e, solo, level);
        check(&format!("{key} solo: the pass alone"), compare(&x, &p, &[0, 1, 2]));
        let (x, _, _) = grab(&mut e, cmp, level);
        check("compare: the beauty", compare(&x, &beauty, &[0, 1, 2, 3]));
        // "all passes"
        let gain = |n: &str| all_p.layer_gains(n).and_then(|v| v.first().map(|(_, g)| *g)).unwrap_or([0.0; 3]);
        let (all_rgba, _, _) = grab(&mut e, all, level);
        let mut sum = vec![0f32; all_rgba.len()];
        let mut relit: std::collections::HashMap<String, Vec<f32>> = Default::default();
        for (n, out, src) in &all_passes {
            let (x, _, _) = grab(&mut e, *out, level);
            let (y, _, _) = grab(&mut e, *src, level);
            let g = gain(n);
            let want: Vec<f32> = y.chunks(4).flat_map(|v| [v[0] * g[0], v[1] * g[1], v[2] * g[2], v[3]]).collect();
            check(&format!("all passes: {n} × {:.2}", g[0]), compare(&x, &want, &[0, 1, 2, 3]));
            for (s, v) in sum.iter_mut().zip(&x) {
                *s += v;
            }
            relit.insert(n.clone(), x);
        }
        check("all passes: rgba = the sum of the relit passes", compare(&all_rgba, &sum, &[0, 1, 2]));
        for (n, out, parts) in &aggregates {
            let (x, _, _) = grab(&mut e, *out, level);
            let mut want = x.clone();
            for (q, w) in want.chunks_mut(4).enumerate() {
                for c in 0..3 {
                    w[c] = parts.iter().filter_map(|p| relit.get(p)).map(|v| v[q * 4 + c]).sum();
                }
            }
            check(&format!("all passes: {n} = {}", parts.join(" + ")), compare(&x, &want, &[0, 1, 2]));
        }
        if let Some((n, out, src)) = &other_ids {
            let (x, _, _) = grab(&mut e, *out, level);
            let (y, _, _) = grab(&mut e, *src, level);
            check(&format!("all passes: {n} (no light) as it came"), compare(&x, &y, &[0, 1, 2, 3]));
        }
        let (x, _, _) = grab(&mut e, key_rgba_only, level);
        check(&format!("rgba only: {key} as it came"), compare(&x, &p, &[0, 1, 2, 3]));
        let (x, _, _) = grab(&mut e, key_cmp, level);
        check(&format!("all passes, compare: {key} as it came"), compare(&x, &p, &[0, 1, 2, 3]));
        // how close the summed passes come to the beauty (information)
        let (bad, worst, mean) = compare(&m, &beauty, &[0, 1, 2]);
        println!("(info) mix vs beauty: beyond tolerance {:.3} %, max diff {worst:.4}, mean {mean:.2e}", bad * 100.0);
    }
    println!("{}", if fails == 0 { "LIGHT MIX: CONFORMING" } else { "LIGHT MIX: MISMATCHES" });
    Ok(())
}
