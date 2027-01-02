//! Squares in the image while a Curves layer is edited with a small tile pool: the photo
//! editor's chain (a layer, `curves` Curves adjustments each blended over what is below) on a
//! large image, viewed as the editor views it (the fitted view, 50 %, 100 %): still, the curve
//! dragged (the view one level coarser), then released (the full resolution refined a few tiles a
//! frame over the coarse view), a histogram computed after the view each frame. Every tile shown
//! is read back and compared with the same tile computed by an engine with a large pool; a tile
//! of the view that no level shows is a hole (drawn black by the editor: a square).
//! `photo_pool_repro pool_MB [curves [view_w view_h [png_prefix [width height]]]]`
//! (lavapipe: VK_DRIVER_FILES and WGPU_BACKEND=vulkan). GEAR_COMP_REPRO_DX12SIM=1 with GEAR_COMP_REPRO_OLD:
//! the tiles a DX12 view past 512 MiB of their pool buffer loses on an AMD chip (the pool's old
//! layout, one buffer up to 2 GB) shown lost, as that chip showed them; the new layout keeps every
//! buffer within 512 MiB on DX12, nothing is lost there.
use adam_core::{level_count, level_size, tile_grid, TileCoord, TILE};
use adam_engine::{Engine, NodeKind, PhotoAdjustParams, Source, TileRef, TiledData, NONE, RGBA, SLOT_U32};
use std::collections::HashMap;
use std::sync::Arc;

fn image(w: u32, h: u32) -> Arc<TiledData> {
    use rayon::prelude::*;
    let (tx, ty) = tile_grid(w, h);
    let wpt = SLOT_U32 as usize;
    let mut data = vec![0u32; (tx * ty) as usize * wpt];
    data.par_chunks_mut(wpt).enumerate().for_each(|(i, tile)| {
        let (cx, cy) = ((i as u32 % tx) * TILE, (i as u32 / tx) * TILE);
        for y in 0..TILE {
            for x in 0..TILE {
                let (px, py) = (cx + x, cy + y);
                let mut hsh = (px.wrapping_mul(0x9E37_79B1) ^ py.wrapping_mul(0x85EB_CA77)).wrapping_mul(0xC2B2_AE3D);
                hsh ^= hsh >> 15;
                let n = (hsh & 0xffff) as f32 / 65535.0 * 0.15;
                let g = px as f32 / w as f32 * 0.8;
                let v = py as f32 / h as f32 * 0.8;
                let f = |a: f32| half::f16::from_f32(a).to_bits() as u32;
                let k = ((y * TILE + x) * 2) as usize;
                tile[k] = f(g + n) | (f(v + n) << 16);
                tile[k + 1] = f(0.6 - 0.4 * g + n) | (f(1.0) << 16);
            }
        }
    });
    Arc::new(TiledData { tiles_x: tx, tiles_y: ty, words_per_tile: wpt, data })
}

/// The editor's chain: the layer blended on nothing, then `curves` Curves adjustments, each
/// reading the composite below and blended over it. Returns the adjustments and the top.
fn chain(e: &mut Engine, data: Arc<TiledData>, w: u32, h: u32, curves: usize) -> (Vec<usize>, usize) {
    e.sources.push(Source::from_memory("Layer 1", w, h, data, "1"));
    let read = e.graph.add("Layer 1", NodeKind::read(0, "Layer 1"), vec![], [0.0, 0.0]);
    let mut below = e.graph.add("b0", NodeKind::LayerBlend(Box::default()), vec![Some(read), None, None, None], [0.0, 0.0]);
    let mut adj = Vec::new();
    for k in 0..curves {
        let a = e.graph.add("Curves", NodeKind::PhotoAdjust(Box::new(curve(k as u32))), vec![Some(below), None], [0.0, 0.0]);
        below = e.graph.add("b", NodeKind::LayerBlend(Box::default()), vec![Some(a), Some(below), None, None], [0.0, 0.0]);
        adj.push(a);
    }
    (adj, below)
}

fn curve(k: u32) -> PhotoAdjustParams {
    let m = 0.42 + 0.02 * (k % 5) as f32;
    PhotoAdjustParams { kind: 2, curves: [vec![[0.0, 0.0], [m, 1.0 - m], [1.0, 1.0]], vec![], vec![], vec![]], ..Default::default() }
}

fn set_curve(e: &mut Engine, adj: usize, k: u32) {
    if let Some(n) = e.graph.get_mut(adj) {
        n.kind = NodeKind::PhotoAdjust(Box::new(curve(k)));
    }
}

/// A view: its top-left corner in image pixels and the image pixels a screen pixel.
#[derive(Clone, Copy)]
struct View {
    x: f32,
    y: f32,
    scale: f32,
    vw: f32,
    vh: f32,
}

fn view_tiles(w: u32, h: u32, level: u32, v: View) -> Vec<TileCoord> {
    let d = (1u32 << level) as f32;
    let (lw, lh) = level_size(w, h, level);
    let (gx, gy) = tile_grid(lw, lh);
    let t = TILE as f32;
    let tx0 = ((v.x / d / t).floor().max(0.0)) as u32;
    let ty0 = ((v.y / d / t).floor().max(0.0)) as u32;
    let tx1 = ((((v.x + v.vw * v.scale) / d / t).ceil()).max(0.0) as u32).min(gx);
    let ty1 = ((((v.y + v.vh * v.scale) / d / t).ceil()).max(0.0) as u32).min(gy);
    (ty0..ty1).flat_map(|ty| (tx0..tx1).map(move |tx| TileCoord { tx, ty })).collect()
}

/// The histogram after the view: its own frame, a level of at most 512 px.
fn histogram(e: &mut Engine, n: usize, w: u32, h: u32) {
    let levels = level_count(w, h);
    let mut level = 0;
    while level + 1 < levels && level_size(w, h, level).0.max(level_size(w, h, level).1) > 512 {
        level += 1;
    }
    let (lw, lh) = level_size(w, h, level);
    let (gx, gy) = tile_grid(lw, lh);
    let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    e.begin_frame();
    let _ = e.eval(n, RGBA, level, &tiles);
    e.end_frame();
}

type Layer = (u32, Vec<TileCoord>, Vec<TileRef>);

/// Tiles shown that differ from the reference, and the pixels of every tile shown.
fn check(
    e: &mut Engine,
    r: &mut Engine,
    rtop: usize,
    layer: &Layer,
    px: &mut HashMap<(u32, u32, u32), Vec<u32>>,
    lost: &dyn Fn(u32) -> bool,
) -> (usize, f32) {
    let (level, tiles, refs) = layer;
    let got = e.read_tiles_half(refs);
    r.begin_frame();
    let want_refs = r.eval(rtop, RGBA, *level, tiles);
    r.end_frame();
    let want = r.read_tiles_half(&want_refs);
    let (mut bad, mut worst) = (0, 0.0f32);
    for k in 0..tiles.len() {
        if refs[k][0] == NONE || refs[k].iter().any(|&s| s != NONE && lost(s)) {
            continue;
        }
        let (a, b) = (&got[k], &want[k]);
        let mut m = 0.0f32;
        for (x, y) in a.iter().zip(b) {
            for s in [0, 16] {
                let fa = half::f16::from_bits((x >> s) as u16).to_f32();
                let fb = half::f16::from_bits((y >> s) as u16).to_f32();
                let d = (fa - fb).abs();
                m = if d.is_nan() { f32::INFINITY } else { m.max(d) };
            }
        }
        if a.len() != b.len() || m > 1.0 / 255.0 {
            bad += 1;
        }
        worst = worst.max(m);
        px.insert((*level, tiles[k].tx, tiles[k].ty), a.clone());
    }
    (bad, worst)
}

/// What the view shows, as the editor draws it (the layers bottom to top, a tile missing from all
/// of them black), and how many of the view's tiles at its level no layer covers.
fn picture(layers: &[Layer], px: &HashMap<(u32, u32, u32), Vec<u32>>, v: View, w: u32, h: u32) -> (image::RgbImage, usize) {
    let (iw, ih) = (v.vw as u32, v.vh as u32);
    let mut img = image::RgbImage::new(iw, ih);
    let enc = |c: f32| {
        let c = c.clamp(0.0, 1.0);
        let s = if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
        (s * 255.0 + 0.5) as u8
    };
    for sy in 0..ih {
        for sx in 0..iw {
            let fx = v.x + (sx as f32 + 0.5) * v.scale;
            let fy = v.y + (sy as f32 + 0.5) * v.scale;
            if fx < 0.0 || fy < 0.0 || fx >= w as f32 || fy >= h as f32 {
                img.put_pixel(sx, sy, image::Rgb([40, 40, 40]));
                continue;
            }
            let mut c = [0u8; 3];
            for (l, _, _) in layers.iter().rev() {
                let d = (1u32 << l) as f32;
                let (lx, ly) = ((fx / d) as u32, (fy / d) as u32);
                if let Some(t) = px.get(&(*l, lx / TILE, ly / TILE)) {
                    let i = (((ly % TILE) * TILE + lx % TILE) * 2) as usize;
                    let f = |x: u32| half::f16::from_bits(x as u16).to_f32();
                    c = [enc(f(t[i])), enc(f(t[i] >> 16)), enc(f(t[i + 1]))];
                    break;
                }
            }
            img.put_pixel(sx, sy, image::Rgb(c));
        }
    }
    // holes: tiles of the finest layer's level no layer covers
    let (lf, tf, _) = layers.last().expect("a layer");
    let holes = tf
        .iter()
        .filter(|t| {
            !layers.iter().any(|(l, _, _)| {
                let k = l.saturating_sub(*lf);
                l >= lf && px.contains_key(&(*l, t.tx >> k, t.ty >> k))
            })
        })
        .count();
    (img, holes)
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let arg = |i: usize, d: u32| a.get(i).and_then(|v| v.parse::<u32>().ok()).unwrap_or(d);
    let pool = arg(1, 250) as u64;
    let curves = arg(2, 1) as usize;
    let (vw, vh) = (arg(3, 1920) as f32, arg(4, 1080) as f32);
    let png = a.get(5).filter(|p| !p.is_empty() && *p != "-").cloned();
    let (w, h) = (arg(6, 11000), arg(7, 7333));
    // GEAR_COMP_REPRO_OLD=1: the viewer as it was (no hold_retire, no coarser levels under the holes)
    let old = std::env::var_os("GEAR_COMP_REPRO_OLD").is_some();
    let dx12_sim = old && std::env::var_os("GEAR_COMP_REPRO_DX12SIM").is_some();
    let data = image(w, h);
    let (mut e, _, info) = adam_render::headless_engine(pool)?;
    let (mut r, _, _) = adam_render::headless_engine(4000)?;
    eprintln!(
        "{info}: pool {pool} MB ({} slots, {} a buffer), image {w} x {h}, {curves} Curves, view {vw} x {vh}{}",
        e.slots,
        e.slots_per_buffer,
        if old { ", old viewer" } else { "" }
    );
    // the old layout on DX12: one buffer of the whole pool (up to 2 GB), a slot at its own index
    // in it, whatever this device's split
    let lost = move |s: u32| dx12_sim && s >= (adam_engine::DX12_VIEW_MAX_BYTES / adam_engine::SLOT_BYTES) as u32;
    let (adj, top) = chain(&mut e, data.clone(), w, h, curves);
    let (radj, rtop) = chain(&mut r, data, w, h, curves);
    let levels = level_count(w, h);
    let fit = (w as f32 / vw).max(h as f32 / vh);
    let mut k = 0u32;
    let (mut total_bad, mut total_holes) = (0, 0);
    let mut prev_level: Option<u32> = None;
    for (name, scale, cx, cy) in [("fit", fit, 0.5, 0.5), ("50", 2.0, 0.4, 0.45), ("100", 1.0, 0.6, 0.55)] {
        let v = View { x: cx * w as f32 - vw * scale * 0.5, y: cy * h as f32 - vh * scale * 0.5, scale, vw, vh };
        let level = (scale.max(1.0).log2().floor() as u32).min(levels - 1);
        // 0..4 still, 4..9 the curve dragged (one level coarser), then released and refined
        let mut refine: Option<(u32, Vec<TileCoord>, usize)> = None;
        let mut worst_holes: Option<(usize, image::RgbImage)> = None;
        for f in 0..24 {
            let dragging = (4..9).contains(&f);
            if dragging {
                k += 1;
                set_curve(&mut e, adj[adj.len() - 1], k);
                set_curve(&mut r, radj[radj.len() - 1], k);
            }
            if !old {
                e.hold_retire();
            }
            let tiles = view_tiles(w, h, level, v);
            e.begin_frame();
            // the layers drawn, bottom to top
            let mut shown: Vec<Layer> = Vec::new();
            if dragging {
                let l = (level + 1).min(levels - 1);
                let t = view_tiles(w, h, l, v);
                let s = e.eval_fit(top, RGBA, l, &t);
                shown.push((l, t, s));
                refine = None;
                prev_level = Some(l);
            } else if f >= 9 && (refine.is_some() || prev_level.is_some_and(|p| p > level)) {
                let (coarse, done, batch) = refine.get_or_insert((prev_level.unwrap_or(level), Vec::new(), 2));
                let mut rest: Vec<TileCoord> = tiles.iter().filter(|t| !done.contains(t)).copied().collect();
                let c = (
                    tiles.iter().map(|t| t.tx).sum::<u32>() as f32 / tiles.len() as f32,
                    tiles.iter().map(|t| t.ty).sum::<u32>() as f32 / tiles.len() as f32,
                );
                rest.sort_by(|p, q| {
                    ((p.tx as f32 - c.0).powi(2) + (p.ty as f32 - c.1).powi(2))
                        .total_cmp(&((q.tx as f32 - c.0).powi(2) + (q.ty as f32 - c.1).powi(2)))
                });
                let n = (*batch).min(rest.len());
                *batch = (*batch * 2).min(512);
                let mut want = done.clone();
                want.extend_from_slice(&rest[..n]);
                *done = want.clone();
                let coarse = *coarse;
                let fs = e.eval_fit(top, RGBA, level, &want);
                if n == rest.len() {
                    refine = None;
                    prev_level = Some(level);
                    shown.push((level, want, fs));
                } else {
                    let ct = view_tiles(w, h, coarse, v);
                    let cs = e.eval_fit(top, RGBA, coarse, &ct);
                    shown.push((coarse, ct, cs));
                    shown.push((level, want, fs));
                }
            } else {
                let s = e.eval_fit(top, RGBA, level, &tiles);
                shown.push((level, tiles.clone(), s));
                prev_level = Some(level);
            }
            if !old {
                let (bl, bt, bs) = shown[0].clone();
                let under = e.eval_under(top, RGBA, bl, &bt, &bs);
                shown.splice(0..0, under);
            }
            let held: Vec<TileRef> = shown.iter().flat_map(|s| s.2.iter().copied()).collect();
            e.hold(&held);
            let fit_info = e.last_fit;
            let st = e.stats;
            e.end_frame();
            histogram(&mut e, top, w, h);
            let mut px = HashMap::new();
            let mut bad = 0;
            let mut worst = 0.0f32;
            for layer in &shown {
                let (b, m) = check(&mut e, &mut r, rtop, layer, &mut px, &lost);
                bad += b;
                worst = worst.max(m);
            }
            let (img, holes) = picture(&shown, &px, v, w, h);
            total_bad += bad;
            total_holes += holes;
            if bad + holes > 0 || f % 8 == 0 {
                let lv: Vec<String> =
                    shown.iter().map(|(l, t, s)| format!("L{l}:{}/{}", s.iter().filter(|x| x[0] != NONE).count(), t.len())).collect();
                println!(
                    "{name:4} frame {f:2} layers [{}] wrong {bad} holes {holes} worst {worst:.4} fit {fit_info:?} oom {} evictions {}",
                    lv.join(" "),
                    st.out_of_memory,
                    st.evictions
                );
            }
            if worst_holes.as_ref().is_none_or(|(n, _)| holes > *n || (holes == *n && f == 3)) {
                worst_holes = Some((holes, img));
            }
        }
        if let (Some(p), Some((_, img))) = (&png, worst_holes) {
            img.save(format!("{p}_{name}.png"))?;
        }
    }
    println!("pool {pool} MB, {curves} Curves: {total_bad} wrong tiles, {total_holes} holes shown");
    Ok(())
}
