//! Does the viewer show the same image as the export? A node's output as exact export at full
//! resolution, reduced by averaging to level L, against the viewer's at level L: mean
//! brightness per channel, and 16 px zones of level L that differ by more than 2 %.
//! `node_fidelity scene.gcomp Node [levels] [Nodes to enable,…]`
use adam_core::{level_size, tile_grid, TileCoord, TILE};
use adam_engine::{Engine, Graph, NONE, RGBA};
use std::path::PathBuf;

fn image(e: &mut Engine, n: usize, level: u32) -> (Vec<f32>, usize, usize) {
    let (w0, h0) = e.graph.size(n, &e.sources);
    let (w, h) = level_size(w0, h0, level);
    let (gx, gy) = tile_grid(w, h);
    let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    // Digital Film grain computed separately: a first tile starts it, we wait until it is
    // ready, then everything is recomputed with it (only once per level)
    // (exact export: the grain is computed in place, and the cache keeps what the export prepared)
    if !e.exact {
        e.begin_frame();
        let _ = e.eval(n, RGBA, level, &tiles[..1]);
        e.end_frame();
        while e.dfilm_poll() {
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        e.clear_cache();
    }
    let (w, h) = (w as usize, h as usize);
    let mut img = vec![0f32; w * h * 3];
    let t = TILE as usize;
    let (mut next, mut band) = (0, 64);
    while next < tiles.len() {
        let b = &tiles[next..(next + band).min(tiles.len())];
        e.begin_frame();
        let refs = e.eval(n, RGBA, level, b);
        e.end_frame();
        // grain still in progress (should no longer happen): band redone once ready
        if e.dfilm_poll() {
            while e.dfilm_poll() {
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            e.discard_frame();
            continue;
        }
        if refs.iter().any(|r| r[0] == NONE) || e.stats.out_of_memory > 0 {
            e.discard_frame();
            if band == 1 {
                panic!("tile {:?} cannot be computed (video memory)", b[0]);
            }
            band = (band / 2).max(1);
            continue;
        }
        for (tc, words) in b.iter().zip(e.read_tiles_half(&refs)) {
            for py in 0..t {
                for px in 0..t {
                    let (x, y) = (tc.tx as usize * t + px, tc.ty as usize * t + py);
                    if x >= w || y >= h {
                        continue;
                    }
                    let i = (py * t + px) * 2;
                    let o = (y * w + x) * 3;
                    img[o] = half::f16::from_bits(words[i] as u16).to_f32();
                    img[o + 1] = half::f16::from_bits((words[i] >> 16) as u16).to_f32();
                    img[o + 2] = half::f16::from_bits(words[i + 1] as u16).to_f32();
                }
            }
        }
        next += b.len();
    }
    (img, w, h)
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let levels: Vec<u32> = a.get(3).map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or(vec![1, 2, 3, 4, 5]);
    let (mut e, _, _) = adam_render::headless_engine(14000)?;
    e.graph = Graph::load(&PathBuf::from(&a[1]))?;
    e.resolve_reads();
    for name in a.get(4).map(|s| s.split(',').map(String::from).collect::<Vec<_>>()).unwrap_or_default() {
        let found = e.graph.ids().find(|&i| e.graph.get(i).unwrap().name == name);
        if let Some(i) = found {
            e.graph.get_mut(i).unwrap().disabled = false;
        }
    }
    e.graph.rehash(&e.sources);
    for s in 0..e.sources.len() {
        e.preload_source(s);
    }
    let n = e.graph.ids().find(|&i| e.graph.get(i).unwrap().name == a[2]).expect("node");
    e.exact = true;
    e.prepare_exact(n)?;
    let (r0, w0, h0) = image(&mut e, n, 0);
    e.unpin_all();
    e.exact = false;
    e.clear_cache();
    let mean = |v: &[f32]| -> [f64; 3] {
        let mut m = [0f64; 3];
        for p in v.chunks(3) {
            for c in 0..3 {
                m[c] += p[c] as f64;
            }
        }
        m.map(|x| x / (v.len() / 3) as f64)
    };
    let m0 = mean(&r0);
    println!("{}: export, mean r g b {:.4} {:.4} {:.4}", a[2], m0[0], m0[1], m0[2]);
    for &l in &levels {
        let t0 = std::time::Instant::now();
        let (v, w, h) = image(&mut e, n, l);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let f = 1usize << l;
        // export reduced to level l
        let mut r = vec![0f32; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    let (mut s, mut k) = (0f64, 0usize);
                    for yy in y * f..((y + 1) * f).min(h0) {
                        for xx in x * f..((x + 1) * f).min(w0) {
                            s += r0[(yy * w0 + xx) * 3 + c] as f64;
                            k += 1;
                        }
                    }
                    r[(y * w + x) * 3 + c] = (s / k.max(1) as f64) as f32;
                }
            }
        }
        // DUMP=folder: viewer | reduced export | difference (×5), as .ppm
        if let Ok(dir) = std::env::var("DUMP") {
            let enc = |x: f32| ((x.max(0.0) / (1.0 + x.max(0.0))).powf(1.0 / 2.2) * 255.0) as u8;
            let mut out = format!("P6
{} {h}
255
", w * 3).into_bytes();
            for y in 0..h {
                for k in 0..3 {
                    for x in 0..w {
                        for c in 0..3 {
                            let o = (y * w + x) * 3 + c;
                            out.push(match k {
                                0 => enc(v[o]),
                                1 => enc(r[o]),
                                _ => (((v[o] - r[o]).abs() / r[o].abs().max(0.05)) * 5.0 * 255.0).min(255.0) as u8,
                            });
                        }
                    }
                }
            }
            std::fs::write(format!("{dir}/fid_{}_l{l}.ppm", a[2].replace(' ', "_")), out)?;
        }
        let (mv, mr) = (mean(&v), mean(&r));
        let z = 16usize;
        let (mut zn, mut zbad, mut zworst) = (0usize, 0usize, 0f64);
        for zy in (0..h).step_by(z) {
            for zx in (0..w).step_by(z) {
                let (mut sv, mut sr) = ([0f64; 3], [0f64; 3]);
                for y in zy..(zy + z).min(h) {
                    for x in zx..(zx + z).min(w) {
                        for c in 0..3 {
                            sv[c] += v[(y * w + x) * 3 + c] as f64;
                            sr[c] += r[(y * w + x) * 3 + c] as f64;
                        }
                    }
                }
                zn += 1;
                let mut d = 0f64;
                for c in 0..3 {
                    d = d.max((sv[c] - sr[c]).abs() / sr[c].abs().max(sv[c].abs()).max(1e-3 * (z * z) as f64));
                }
                zworst = zworst.max(d);
                zbad += (d > 0.02) as usize;
            }
        }
        println!(
            "  level {l} ({:.0} ms): viewer / export r {:.1} % g {:.1} % b {:.1} %; zones more than 2 % off: {zbad}/{zn}, worst {:.1} %",
            ms,
            mv[0] / mr[0] * 100.0,
            mv[1] / mr[1] * 100.0,
            mv[2] / mr[2] * 100.0,
            zworst * 100.0
        );
        e.clear_cache();
    }
    Ok(())
}
