//! Grain signature of a Digital Film / Grain: image with grain − without grain, at the centre, at
//! each level: standard deviation per channel, correlation between channels, correlation between neighbours
//! (grain size). GEAR_COMP_GRAIN_C1=1: GearFilm grain (reference); otherwise GPU grain.
//! `grain_stats scene.gcomp Node`
use adam_core::{level_size, tile_grid, TileCoord, TILE};
use adam_engine::{Engine, Graph, NodeKind, NONE, RGBA};
use std::path::PathBuf;

fn grab(e: &mut Engine, n: usize, level: u32, tiles: &[TileCoord], w: usize) -> Vec<[f32; 3]> {
    let t = TILE as usize;
    for _ in 0..400 {
        e.begin_frame();
        let r = e.eval(n, RGBA, level, tiles);
        e.end_frame();
        let busy = e.dfilm_poll();
        if !busy && r.iter().all(|x| x[0] != NONE) && e.stats.out_of_memory == 0 {
            let (x0, y0) = (tiles[0].tx as usize, tiles[0].ty as usize);
            let tw = tiles.iter().map(|c| c.tx as usize).max().unwrap() - x0 + 1;
            let th = tiles.iter().map(|c| c.ty as usize).max().unwrap() - y0 + 1;
            let mut img = vec![[0f32; 3]; tw * t * th * t];
            for (c, words) in tiles.iter().zip(e.read_tiles_half(&r)) {
                for py in 0..t {
                    for px in 0..t {
                        let i = (py * t + px) * 2;
                        let o = ((c.ty as usize - y0) * t + py) * tw * t + (c.tx as usize - x0) * t + px;
                        img[o] = [half::f16::from_bits(words[i] as u16).to_f32(), half::f16::from_bits((words[i] >> 16) as u16).to_f32(), half::f16::from_bits(words[i + 1] as u16).to_f32()];
                    }
                }
            }
            let _ = w;
            return img;
        }
        std::thread::sleep(std::time::Duration::from_millis(30));
    }
    panic!("image never complete");
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let (mut e, _, _) = adam_render::headless_engine(14000)?;
    e.graph = Graph::load(&PathBuf::from(&a[1]))?;
    e.resolve_reads();
    for s in 0..e.sources.len() {
        e.preload_source(s);
    }
    let n = e.graph.ids().find(|&i| e.graph.get(i).unwrap().name == a[2]).expect("node");
    e.graph.get_mut(n).unwrap().disabled = false;
    let (w0, h0) = e.graph.size(n, &e.sources);
    for level in 0..4u32 {
        let (w, h) = level_size(w0, h0, level);
        let (gx, gy) = tile_grid(w, h);
        let (cx, cy) = (gx / 2, gy / 2);
        let tiles: Vec<TileCoord> = (cy.saturating_sub(1)..(cy + 1).min(gy)).flat_map(|ty| (cx.saturating_sub(1)..(cx + 1).min(gx)).map(move |tx| TileCoord { tx, ty })).collect();
        let tw = (tiles.iter().map(|c| c.tx).max().unwrap() - tiles[0].tx + 1) as usize * TILE as usize;
        let set = |e: &mut Engine, on: bool| {
            if let Some(NodeKind::DigitalFilm(dp)) = e.graph.get_mut(n).map(|x| &mut x.kind) {
                dp.grain.enabled = on;
            }
        };
        set(&mut e, true);
        let with = grab(&mut e, n, level, &tiles, tw);
        set(&mut e, false);
        let without = grab(&mut e, n, level, &tiles, tw);
        set(&mut e, true);
        let d: Vec<[f64; 3]> = with.iter().zip(&without).map(|(a, b)| [0, 1, 2].map(|c| (a[c] - b[c]) as f64)).collect();
        let cnt = d.len() as f64;
        let mean: [f64; 3] = [0, 1, 2].map(|c| d.iter().map(|v| v[c]).sum::<f64>() / cnt);
        let var: [f64; 3] = [0, 1, 2].map(|c| d.iter().map(|v| (v[c] - mean[c]).powi(2)).sum::<f64>() / cnt);
        let cov = |a: usize, b: usize| d.iter().map(|v| (v[a] - mean[a]) * (v[b] - mean[b])).sum::<f64>() / cnt / (var[a] * var[b]).sqrt().max(1e-12);
        // correlation with the right neighbour, at 1 and 2 pixels (grain size)
        let lag = |c: usize, k: usize| {
            let mut s = 0.0;
            let mut m = 0.0;
            for (i, v) in d.iter().enumerate() {
                if (i % tw) + k < tw {
                    s += (v[c] - mean[c]) * (d[i + k][c] - mean[c]);
                    m += 1.0;
                }
            }
            s / m / var[c].max(1e-12)
        };
        println!(
            "level {level}: standard deviation r {:.4} g {:.4} b {:.4} | corr r-g {:.2} r-b {:.2} | neighbour 1 px r {:.2} g {:.2} b {:.2} | 2 px g {:.2}",
            var[0].sqrt(), var[1].sqrt(), var[2].sqrt(), cov(0, 1), cov(0, 2), lag(0, 1), lag(1, 1), lag(2, 1), lag(1, 2)
        );
    }
    Ok(())
}
