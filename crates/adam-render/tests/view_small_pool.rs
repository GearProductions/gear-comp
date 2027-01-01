//! A view that does not fit in the tile pool (a small graphics card): what it shows is the image a
//! large pool gives, never a hole (a tile left missing, drawn black: squares in the image) nor a
//! tile of something else. On the processor (lavapipe), the same every time; skipped without it.

use adam_core::{level_count, level_size, tile_grid, TileCoord, TILE};
use adam_engine::{Engine, NodeKind, PhotoAdjustParams, Source, TileRef, TiledData, NONE, RGBA, SLOT_U32};
use std::sync::Arc;

fn image(w: u32, h: u32) -> Arc<TiledData> {
    let (tx, ty) = tile_grid(w, h);
    let wpt = SLOT_U32 as usize;
    let mut data = vec![0u32; (tx * ty) as usize * wpt];
    let f = |a: f32| half::f16::from_f32(a).to_bits() as u32;
    for (i, tile) in data.chunks_mut(wpt).enumerate() {
        let (cx, cy) = ((i as u32 % tx) * TILE, (i as u32 / tx) * TILE);
        for y in 0..TILE {
            for x in 0..TILE {
                let (px, py) = (cx + x, cy + y);
                let n = ((px.wrapping_mul(2654435761) ^ py.wrapping_mul(40503)) % 97) as f32 / 97.0 * 0.1;
                let k = ((y * TILE + x) * 2) as usize;
                tile[k] = f(px as f32 / w as f32 * 0.8 + n) | (f(py as f32 / h as f32 * 0.8 + n) << 16);
                tile[k + 1] = f(0.5 + n) | (f(1.0) << 16);
            }
        }
    }
    Arc::new(TiledData { tiles_x: tx, tiles_y: ty, words_per_tile: wpt, data })
}

fn curve(m: f32) -> NodeKind {
    NodeKind::PhotoAdjust(Box::new(PhotoAdjustParams {
        kind: 2,
        curves: [vec![[0.0, 0.0], [m, 1.0 - m], [1.0, 1.0]], vec![], vec![], vec![]],
        ..Default::default()
    }))
}

/// The photo editor's chain: a layer, then three Curves layers each blended over what is below.
fn chain(e: &mut Engine, data: Arc<TiledData>, w: u32, h: u32) -> (usize, usize) {
    e.sources.push(Source::from_memory("Layer 1", w, h, data, "1"));
    let read = e.graph.add("Layer 1", NodeKind::read(0, "Layer 1"), vec![], [0.0, 0.0]);
    let mut below = e.graph.add("b0", NodeKind::LayerBlend(Box::default()), vec![Some(read), None, None, None], [0.0, 0.0]);
    let mut last = 0;
    for k in 0..3 {
        last = e.graph.add("Curves", curve(0.4 + 0.03 * k as f32), vec![Some(below), None], [0.0, 0.0]);
        below = e.graph.add("b", NodeKind::LayerBlend(Box::default()), vec![Some(last), Some(below), None, None], [0.0, 0.0]);
    }
    (last, below)
}

fn engine(pool_mb: u64) -> Option<Engine> {
    let (e, device, _) = adam_render::headless_engine_on(Some(pool_mb), Some("cpu")).ok()?;
    adam_engine::soft_gpu::is_cpu(&device.adapter_info()).then_some(e)
}

type Layer = (u32, Vec<TileCoord>, Vec<TileRef>);

/// The largest difference between what `layers` show (the finest tile present at each place of
/// `tiles` at `level`) and the reference, and how many places no layer shows.
fn compare(e: &mut Engine, r: &mut Engine, rtop: usize, level: u32, tiles: &[TileCoord], layers: &[Layer]) -> (f32, usize) {
    let (mut worst, mut holes) = (0.0f32, 0);
    for t in tiles {
        // the finest layer holding this place, and the reference at that layer's level
        let Some((l, tc, s)) = layers.iter().rev().find_map(|(l, ts, ss)| {
            let k = l - level;
            let tc = TileCoord { tx: t.tx >> k, ty: t.ty >> k };
            ts.iter().position(|x| *x == tc).filter(|&i| ss[i][0] != NONE).map(|i| (*l, tc, ss[i]))
        }) else {
            holes += 1;
            continue;
        };
        let got = e.read_tile(s);
        r.begin_frame();
        let want = r.eval(rtop, RGBA, l, &[tc]);
        r.end_frame();
        let want = r.read_tile(want[0]);
        for (a, b) in got.iter().zip(&want) {
            for sh in [0, 16] {
                let d = (half::f16::from_bits((a >> sh) as u16).to_f32() - half::f16::from_bits((b >> sh) as u16).to_f32()).abs();
                worst = worst.max(if d.is_nan() { f32::INFINITY } else { d });
            }
        }
    }
    (worst, holes)
}

#[test]
fn small_pool_shows_the_large_pool_image() {
    let (w, h) = (4000, 3000);
    let (Some(mut e), Some(mut r)) = (engine(32), engine(2000)) else { return };
    let data = image(w, h);
    let (adj, top) = chain(&mut e, data.clone(), w, h);
    let (radj, rtop) = chain(&mut r, data, w, h);
    // the 100 % view, 1920 x 1080 in the middle: more tiles with their chain than the pool holds
    let mut tiles: Vec<TileCoord> = (3..8).flat_map(|ty| (4..12).map(move |tx| TileCoord { tx, ty })).collect();
    let levels = level_count(w, h);
    let mut was_short = false;
    for k in 0..7 {
        if k == 6 {
            // The first 40 outputs can all fit in bands. Ask for more than the 64 slots.
            tiles = (2..10).flat_map(|ty| (3..13).map(move |tx| TileCoord { tx, ty })).collect();
        }
        // the curve dragged: every tile of the chain above it new
        for (eng, n) in [(&mut e, adj), (&mut r, radj)] {
            eng.graph.get_mut(n).unwrap().kind = curve(0.3 + 0.05 * k as f32);
        }
        e.hold_retire();
        e.begin_frame();
        let s = e.eval_fit(top, RGBA, 0, &tiles);
        was_short |= s.iter().any(|x| x[0] == NONE);
        // refining: the coarse image under, a second eval_fit of the frame
        let coarse = 2.min(levels - 1);
        let (cw, ch) = level_size(w, h, coarse);
        let (gx, gy) = tile_grid(cw, ch);
        let ctiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
        let cs = e.eval_fit(top, RGBA, coarse, &ctiles);
        let mut layers: Vec<Layer> = vec![(coarse, ctiles.clone(), cs.clone())];
        layers.splice(0..0, e.eval_under(top, RGBA, coarse, &ctiles, &cs));
        layers.push((0, tiles.clone(), s.clone()));
        let held: Vec<TileRef> = layers.iter().flat_map(|l| l.2.iter().copied()).collect();
        e.hold(&held);
        e.end_frame();
        // a histogram after the view, in a frame of its own
        e.begin_frame();
        let _ = e.eval(top, RGBA, levels - 1, &[TileCoord { tx: 0, ty: 0 }]);
        e.end_frame();
        let (worst, holes) = compare(&mut e, &mut r, rtop, 0, &tiles, &layers);
        assert_eq!(holes, 0, "pass {k}: places of the view no level shows");
        assert_eq!(worst, 0.0, "pass {k}: a tile shown differs from the large pool's");
    }
    assert!(was_short, "the pool was meant to be too small for the view");
}

/// A chain of nodes that each read the one above twice (a recomposed render: masks, glows and
/// kernels all come back to the same Read). Once the pool is full nothing more fits in the frame,
/// and every tile refused was asked for again by each path that leads to it: two times more a
/// node, minutes in a window that no longer answered, for no pixel more.
#[test]
fn a_full_pool_does_not_ask_again_for_what_it_refused() {
    let (w, h) = (2560, 1536);
    let build = |e: &mut Engine| {
        e.sources.push(Source::from_memory("Layer 1", w, h, image(w, h), "1"));
        let mut last = e.graph.add("Layer 1", NodeKind::read(0, "Layer 1"), vec![], [0.0, 0.0]);
        for _ in 0..NODES {
            last = e.graph.add("AddMix", NodeKind::AddMix(Box::default()), vec![Some(last), Some(last), None], [0.0, 0.0]);
        }
        last
    };
    const NODES: usize = 14;
    let (Some(mut e), Some(mut r)) = (engine(32), engine(2000)) else { return };
    let (top, rtop) = (build(&mut e), build(&mut r));
    let tiles: Vec<TileCoord> = (0..6).flat_map(|ty| (0..10).map(move |tx| TileCoord { tx, ty })).collect();
    e.begin_frame();
    e.eval(top, RGBA, 0, &tiles);
    e.end_frame();
    let refused = e.stats.out_of_memory as usize;
    e.discard_frame();
    assert!(refused > 0, "the pool was meant to be too small");
    // each node refuses its tiles once, and each of its two readers is told so
    assert!(refused <= 3 * (NODES + 1) * tiles.len(), "{refused} refusals for {} tiles", (NODES + 1) * tiles.len());
    // the view, in bands: the large pool's image
    let shown = &tiles[..16];
    e.begin_frame();
    let s = e.eval_fit(top, RGBA, 0, shown);
    e.hold(&s);
    e.end_frame();
    let (worst, holes) = compare(&mut e, &mut r, rtop, 0, shown, &[(0, shown.to_vec(), s)]);
    assert_eq!((worst, holes), (0.0, 0));
}

/// A long chain where every node reads the tiles around its own: one tile of the view needs far
/// more tiles than the pool holds, in bands or not. The view is computed all the same, each frame
/// going on from the tiles the one before it finished, and it is the large pool's image.
#[test]
fn a_view_bigger_than_the_pool_goes_on_from_what_is_finished() {
    let (w, h) = (2560, 1536);
    let build = |e: &mut Engine| {
        e.sources.push(Source::from_memory("Layer 1", w, h, image(w, h), "1"));
        let mut last = e.graph.add("Layer 1", NodeKind::read(0, "Layer 1"), vec![], [0.0, 0.0]);
        let blurred = NodeKind::Kernel(Box::new(adam_engine::kernel::KernelParams {
            source: "// @input A, B\nfn kernel(p: vec2<i32>) -> vec4<f32> { return mix(A(p + vec2<i32>(9, 0)), B(p - vec2<i32>(0, 7)), 0.5); }".into(),
            inputs: 2,
            ..Default::default()
        }));
        for _ in 0..12 {
            last = e.graph.add("Kernel", blurred.clone(), vec![Some(last), Some(last), None], [0.0, 0.0]);
        }
        last
    };
    // 60 tiles in the image, 13 nodes; 192 slots
    let (Some(mut e), Some(mut r)) = (engine(96), engine(2000)) else { return };
    let (top, rtop) = (build(&mut e), build(&mut r));
    let tiles: Vec<TileCoord> = (0..6).flat_map(|ty| (0..10).map(move |tx| TileCoord { tx, ty })).collect();
    e.begin_frame();
    let one = e.eval(top, RGBA, 0, &tiles[25..26]);
    e.end_frame();
    assert_eq!(one[0][0], NONE, "one tile was meant not to fit");
    e.discard_frame();
    e.begin_frame();
    let s = e.eval_fit(top, RGBA, 0, &tiles);
    e.hold(&s);
    e.end_frame();
    let jobs = e.lifetime.jobs + e.stats.jobs;
    let (worst, holes) = compare(&mut e, &mut r, rtop, 0, &tiles, &[(0, tiles.clone(), s)]);
    assert_eq!((worst, holes), (0.0, 0));
    assert!(jobs < 4 * 12 * 60, "{jobs} jobs: the same tiles were computed again and again");
}

/// A view asked for a slice at a time (`eval_slice`), other work done between two slices: the
/// pixels a whole evaluation gives, with a pool that holds the view and with one that does not.
#[test]
fn slices_give_the_view_a_whole_evaluation_gives() {
    use adam_engine::slices::{Sliced, Slices};
    let (w, h) = (4000, 3000);
    let tiles: Vec<TileCoord> = (3..8).flat_map(|ty| (4..12).map(move |tx| TileCoord { tx, ty })).collect();
    for (pool, max) in [(2000, 7), (64, 25)] {
        let (Some(mut e), Some(mut r)) = (engine(pool), engine(2000)) else { return };
        let data = image(w, h);
        let (_, top) = chain(&mut e, data.clone(), w, h);
        let (_, rtop) = chain(&mut r, data, w, h);
        let (mut job, mut slices) = (Slices::default(), 0);
        let s = loop {
            slices += 1;
            assert!(slices < 500, "pool {pool}: no end to the slices");
            e.begin_frame();
            let got = e.eval_slice(top, RGBA, 0, &tiles, &mut job, max);
            assert_eq!(e.stats.out_of_memory, 0);
            if let Sliced::Done(s) = &got {
                e.hold(s);
            }
            e.end_frame();
            match got {
                Sliced::Done(s) => break s,
                Sliced::More => {}
                Sliced::Stuck => panic!("pool {pool}: stuck"),
            }
            // something else in between (a thumbnail)
            e.begin_frame();
            let _ = e.eval(top, RGBA, level_count(w, h) - 1, &[TileCoord { tx: 0, ty: 0 }]);
            e.end_frame();
        };
        assert!(slices > 4, "{slices} slices");
        let (worst, holes) = compare(&mut e, &mut r, rtop, 0, &tiles, &[(0, tiles.clone(), s)]);
        assert_eq!((worst, holes), (0.0, 0), "pool {pool}");
    }
}

/// A chain with a TemporalSmooth in the middle whose input does not fit in a pool of 192 tiles,
/// even a tile at a time, and a view of four tiles of its end.
fn smooth_that_does_not_fit(e: &mut Engine) -> (usize, Vec<TileCoord>) {
    let (w, h) = (2560, 1536);
    let kernel =
        |source: &str, inputs| NodeKind::Kernel(Box::new(adam_engine::kernel::KernelParams { source: source.into(), inputs, ..Default::default() }));
    let around =
        kernel("// @input A, B\nfn kernel(p: vec2<i32>) -> vec4<f32> { return mix(A(p + vec2<i32>(9, 0)), B(p - vec2<i32>(0, 7)), 0.5); }", 2);
    e.sources.push(Source::from_memory("Layer 1", w, h, image(w, h), "1"));
    let mut last = e.graph.add("Layer 1", NodeKind::read(0, "Layer 1"), vec![], [0.0, 0.0]);
    for k in 0..24 {
        last = e.graph.add("Kernel", around.clone(), vec![Some(last), Some(last), None], [0.0, 0.0]);
        if k == 11 {
            let smooth = adam_engine::TemporalSmoothParams { radius: 1, follow_motion: false, ..Default::default() };
            last = e.graph.add("TemporalSmooth", NodeKind::TemporalSmooth(Box::new(smooth)), vec![Some(last), None], [0.0, 0.0]);
            // (a node with one input, as a Grade: it asks for that image once)
            let one = kernel("// @input A\nfn kernel(p: vec2<i32>) -> vec4<f32> { return A(p); }", 1);
            last = e.graph.add("Kernel", one, vec![Some(last), None], [0.0, 0.0]);
        }
    }
    (last, (2..4).flat_map(|ty| (4..6).map(move |tx| TileCoord { tx, ty })).collect())
}

/// The TemporalSmooth gives nothing, and the nodes below it compute from nothing. The pool full
/// again further down, those tiles are not taken for finished ones: the view was then complete,
/// and black.
#[test]
fn what_follows_an_image_that_did_not_fit_is_never_kept() {
    let (Some(mut e), Some(mut r)) = (engine(96), engine(2000)) else { return };
    let (top, tiles) = smooth_that_does_not_fit(&mut e);
    let (rtop, _) = smooth_that_does_not_fit(&mut r);
    e.begin_frame();
    let s = e.eval_fit(top, RGBA, 0, &tiles);
    e.hold(&s);
    e.end_frame();
    let short = e.stats.out_of_memory;
    let (worst, holes) = compare(&mut e, &mut r, rtop, 0, &tiles, &[(0, tiles.clone(), s)]);
    assert_eq!(worst, 0.0, "{holes} tiles missing, {short} said to be");
    assert_eq!(holes > 0, short > 0, "{holes} tiles missing, {short} said to be");
}

/// The same view in slices: a slice in which the TemporalSmooth gave up leaves nothing behind, so
/// what `eval_fit` gives, once the slices get nowhere, is not that black image either.
#[test]
fn a_slice_keeps_nothing_below_an_image_that_did_not_fit() {
    use adam_engine::slices::{Sliced, Slices};
    // (slices smaller than the pool, and one that outlives it)
    for max in [40, 4000] {
        let (Some(mut e), Some(mut r)) = (engine(96), engine(2000)) else { return };
        let (top, tiles) = smooth_that_does_not_fit(&mut e);
        let (rtop, _) = smooth_that_does_not_fit(&mut r);
        let (mut job, mut slices) = (Slices::default(), 0);
        let s = loop {
            slices += 1;
            assert!(slices < 100, "slices of {max}: no end to them");
            e.begin_frame();
            let s = match e.eval_slice(top, RGBA, 0, &tiles, &mut job, max) {
                Sliced::Done(s) => Some(s),
                Sliced::More => None,
                Sliced::Stuck => Some(e.eval_fit(top, RGBA, 0, &tiles)),
            };
            e.end_frame();
            if let Some(s) = s {
                break s;
            }
        };
        let (worst, holes) = compare(&mut e, &mut r, rtop, 0, &tiles, &[(0, tiles.clone(), s)]);
        assert_eq!((worst, holes), (0.0, tiles.len()), "slices of {max}");
    }
}

#[test]
fn dx12_views_stay_within_512_mib_but_on_a_large_nvidia_pool() {
    use adam_engine::{storage_view_max, DX12_VIEW_MAX_BYTES};
    let info = |backend, vendor| {
        let mut i = wgpu::AdapterInfo::new(wgpu::DeviceType::IntegratedGpu, backend);
        i.vendor = vendor;
        i
    };
    let two_gb = 2u64 << 30;
    // AMD on DX12: 512 MiB per buffer whatever the pool
    assert_eq!(storage_view_max(&info(wgpu::Backend::Dx12, 0x1002), two_gb, 700 << 20), DX12_VIEW_MAX_BYTES);
    assert_eq!(storage_view_max(&info(wgpu::Backend::Dx12, 0x1002), two_gb, 14000 << 20), DX12_VIEW_MAX_BYTES);
    // Vulkan: the device's limit
    assert_eq!(storage_view_max(&info(wgpu::Backend::Vulkan, 0x1002), two_gb, 700 << 20), two_gb);
    // NVIDIA on DX12: 512 MiB while the pool fits in 8 such buffers, the card's limit beyond
    assert_eq!(storage_view_max(&info(wgpu::Backend::Dx12, 0x10de), two_gb, 3000 << 20), DX12_VIEW_MAX_BYTES);
    assert_eq!(storage_view_max(&info(wgpu::Backend::Dx12, 0x10de), two_gb, 14000 << 20), two_gb);
}

#[test]
fn painting_keeps_snapshots_and_reuses_unpainted_tiles() {
    let Some(mut e) = engine(64) else { return };
    let (w, h) = (3 * TILE, TILE);
    let (_, top) = chain(&mut e, image(w, h), w, h);
    let ts = [TileCoord { tx: 0, ty: 0 }, TileCoord { tx: 1, ty: 0 }];
    let grab = |e: &mut Engine, level| {
        e.begin_frame();
        let slots = e.eval(top, RGBA, level, &ts);
        e.end_frame();
        assert!(slots.iter().all(|r| r[0] != NONE));
        e.read_tiles_half(&slots)
    };
    let full = grab(&mut e, 0);
    let half = grab(&mut e, 1);
    let snapshot = e.sources[0].clone();
    let before = snapshot.memory_data().unwrap();
    e.sources.memory_paint(0, &[(0, 0)], |_, _, words| words.fill(0));
    assert_eq!(snapshot.memory_data().unwrap().data, before.data);
    assert_ne!(snapshot.memory_key(), e.sources[0].memory_key());
    assert_eq!(snapshot.memory_tile_key(0, ts[1]), e.sources[0].memory_tile_key(0, ts[1]));
    for (level, old) in [full, half].iter().enumerate() {
        let now = grab(&mut e, level as u32);
        assert_ne!(old[0], now[0]);
        assert_eq!(old[1], now[1]);
        assert_eq!(e.stats.uploads, 1);
    }
    e.sources.memory_commit(0, "2");
    assert_eq!(e.sources[0].file_stamp(), "2");
    assert_eq!(snapshot.file_stamp(), "1");
}
