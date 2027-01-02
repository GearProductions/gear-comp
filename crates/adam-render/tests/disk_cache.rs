//! DiskCache node: a frame computed once is read back from its file bit for bit, the same image
//! at another frame is the same file, anything changed upstream is another key, a damaged file is
//! a miss, the window's reduced views come from it, a Write's render reads it, `--precache`
//! fills it, and the node's Clear empties it. Engine with a graphics card; skipped without one.

use adam_core::{level_size, tile_grid, TileCoord};
use adam_engine::{Engine, NodeKind, TileRef, RGBA};
use std::path::{Path, PathBuf};

fn all_tiles(e: &Engine, n: usize, level: u32) -> Vec<TileCoord> {
    let (w, h) = e.graph.size(n, &e.sources);
    let (lw, lh) = level_size(w, h, level);
    let (gx, gy) = tile_grid(lw, lh);
    (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect()
}

/// Every tile of `n` at `level`, read back (words), in an export (`exact`) or as the window does.
fn image(e: &mut Engine, n: usize, level: u32, exact: bool) -> Vec<Vec<u32>> {
    let tiles = all_tiles(e, n, level);
    e.exact = exact;
    e.begin_frame();
    let refs: Vec<TileRef> = e.eval(n, RGBA, level, &tiles);
    e.end_frame();
    let out = refs.iter().map(|r| e.read_tile(*r)).collect();
    e.exact = false;
    out
}

fn entries(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == adam_engine::node_cache::EXT))
        .collect();
    v.sort();
    v
}

fn set_bypass(e: &mut Engine, dc: usize, on: bool) {
    if let Some(NodeKind::DiskCache(dp)) = e.graph.get_mut(dc).map(|n| &mut n.kind) {
        dp.bypass = on;
    }
}

#[test]
fn disk_cache_node() {
    let dir = std::env::temp_dir().join(format!("adam_disk_cache_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // (this test binary's own folder: the user's is never touched)
    std::env::set_var("GEAR_COMP_NODE_CACHE", dir.join("nodes"));
    std::env::set_var("GEAR_COMP_NODE_CACHE_GB", "4");
    let cache = adam_engine::node_cache::dir().unwrap();
    let Ok((mut e, _, _)) = adam_render::headless_engine(512) else { return };

    // an animated noise (one image per frame), blurred, then cached; a still constant beside it
    let noise = adam_engine::NoiseParams { anim_speed: 1.0, ..Default::default() };
    let c = e.graph.add(
        "Constant",
        NodeKind::Constant(Box::new(adam_engine::ConstantParams { width: 700, height: 300, color: [0.2, 0.4, 0.6, 1.0] })),
        vec![],
        [0.0, 0.0],
    );
    let nz = e.graph.add("Noise", NodeKind::Noise(Box::new(noise)), vec![Some(c), None], [0.0, 0.0]);
    let blur = e.graph.add("Blur", NodeKind::Blur, vec![Some(nz)], [0.0, 0.0]);
    if let Some(n) = e.graph.get_mut(blur) {
        n.params[0] = 6.0;
    }
    let dc = e.graph.add("DiskCache1", NodeKind::DiskCache(Box::default()), vec![Some(blur)], [0.0, 0.0]);
    let still = e.graph.add("DiskCache2", NodeKind::DiskCache(Box::default()), vec![Some(c)], [0.0, 0.0]);
    e.set_frame(1);
    e.graph.rehash(&e.sources);

    // the live image, then the frame cached in an export: one file, bit for bit the same image
    set_bypass(&mut e, dc, true);
    let live = image(&mut e, dc, 0, true);
    set_bypass(&mut e, dc, false);
    assert_eq!(e.node_cache_fill(dc), Ok(true));
    assert_eq!(entries(&cache).len(), 1);
    assert_eq!(e.node_cache_fill(dc), Ok(false), "already on disk");
    e.clear_cache();
    e.node_cache_forget();
    let before = e.node_cache_counters();
    let cached = image(&mut e, dc, 0, true);
    assert_eq!(e.node_cache_counters().disk_reads, before.disk_reads + 1, "read from its file");
    assert_eq!(cached, live, "bit for bit");

    // another frame of the animated noise: another file; the still is one file for every frame
    e.set_frame(2);
    assert_eq!(e.node_cache_fill(dc), Ok(true));
    assert_eq!(e.node_cache_fill(still), Ok(true));
    e.set_frame(3);
    assert_eq!(e.node_cache_fill(still), Ok(false), "the same image at another frame is the same file");
    assert_eq!(entries(&cache).len(), 3);

    // a setting changed upstream: another key, computed again
    e.set_frame(1);
    if let Some(n) = e.graph.get_mut(blur) {
        n.params[0] = 9.0;
    }
    assert_eq!(e.node_cache_fill(dc), Ok(true));
    assert_eq!(entries(&cache).len(), 4);
    if let Some(n) = e.graph.get_mut(blur) {
        n.params[0] = 6.0;
    }

    // a damaged or cut file is a miss (computed and written again), never an image
    e.node_cache_forget();
    for f in entries(&cache) {
        let b = std::fs::read(&f).unwrap();
        std::fs::write(&f, &b[..b.len() * 2 / 3]).unwrap();
    }
    assert_eq!(e.node_cache_fill(dc), Ok(true), "a cut file is computed again");
    e.clear_cache();
    e.node_cache_forget();
    assert_eq!(image(&mut e, dc, 0, true), live);

    // the window (not an export): the frame is kept from its second evaluation, at the level
    // viewed; a level without a file of its own is reduced from the full-resolution one
    set_bypass(&mut e, dc, true);
    let live1 = image(&mut e, dc, 1, false);
    set_bypass(&mut e, dc, false);
    e.clear_cache();
    let n_before = entries(&cache).len();
    let r1 = image(&mut e, dc, 2, false);
    assert_eq!(r1.len(), all_tiles(&e, dc, 2).len());
    e.clear_cache();
    e.node_cache_forget();
    let reads = e.node_cache_counters().disk_reads;
    let _ = image(&mut e, dc, 2, false);
    assert!(e.node_cache_counters().disk_reads > reads, "level 2 served from the full-resolution file");
    assert_eq!(entries(&cache).len(), n_before, "a reduction is never written");
    // level 1 viewed live twice: written at that level, then read back as it was
    let _ = std::fs::remove_dir_all(&cache);
    e.node_cache_forget();
    e.clear_cache();
    let _ = image(&mut e, dc, 1, false);
    e.clear_cache();
    let first = image(&mut e, dc, 1, false);
    e.node_cache_flush();
    assert_eq!(entries(&cache).len(), 1, "the viewed level written");
    assert_eq!(first, live1);
    e.clear_cache();
    e.node_cache_forget();
    assert_eq!(image(&mut e, dc, 1, false), live1);

    // the status line: frame 1 at level 1 (viewed), not at full resolution
    let st = e.node_cache_status(dc, (1, 3)).unwrap();
    assert_eq!((st.cached, st.full, st.total), (1, 0, 3));
    assert!(st.bytes > 0);

    // a Write below reads the cached frame instead of computing the noise and the blur
    let out = dir.join("out.####");
    let w = e.graph.add(
        "Write",
        NodeKind::Write {
            path: out.to_string_lossy().replace('\\', "/"),
            format: "exr32".into(),
            display: String::new(),
            view: String::new(),
            extra: String::new(),
            proj_id: 0,
            cam_id: 2,
            follow_viewer: false,
            range: 1,
            exr_compression: String::new(),
            out_space: String::new(),
            custom_first: 0,
            custom_last: 0,
            skip_existing: false,
            keep_source: false,
        },
        vec![Some(dc)],
        [0.0, 0.0],
    );
    assert_eq!(e.node_cache_fill(dc), Ok(true));
    e.clear_cache();
    e.node_cache_forget();
    let reads = e.node_cache_counters().disk_reads;
    adam_render::render_write(&mut e, w, None, 1).unwrap();
    assert!(e.node_cache_counters().disk_reads > reads, "the render read the cached frame");
    // … and the export of a frame not cached yet leaves it on disk
    e.set_frame(4);
    let n = entries(&cache).len();
    adam_render::render_write(&mut e, w, None, 4).unwrap();
    assert_eq!(entries(&cache).len(), n + 1);

    // the node's Clear removes its files (every upstream state it cached), not the other node's
    e.set_frame(1);
    assert!(e.node_cache_clear_node(dc) > 0);
    assert!(entries(&cache).is_empty());
    assert_eq!(e.node_cache_status(dc, (1, 4)).map(|s| s.cached), Some(0));

    // gear-comp --precache: the frames of a saved scene, then skipped when run again
    let scene = dir.join("shot.adam");
    e.graph.save(&scene).unwrap();
    let args = |s: &[&str]| s.iter().map(|x| x.to_string()).collect::<Vec<_>>();
    let sc = scene.to_string_lossy().to_string();
    let n = entries(&cache).len();
    assert_eq!(adam_render::farm::run(&args(&["--scene", &sc, "--precache", "DiskCache1", "--frames", "5-7", "--pool", "512"])), 0);
    assert_eq!(entries(&cache).len(), n + 3);
    assert_eq!(adam_render::farm::run(&args(&["--scene", &sc, "--precache", "DiskCache1", "--frames", "5-7", "--pool", "512"])), 0);
    assert_eq!(entries(&cache).len(), n + 3, "already cached: skipped");
    assert_eq!(adam_render::farm::run(&args(&["--scene", &sc, "--precache", "Nope", "--pool", "512"])), 2);
    // the window's key is the render process's: the frames it cached are read here
    e.set_frame(6);
    e.clear_cache();
    e.node_cache_forget();
    let reads = e.node_cache_counters().disk_reads;
    let _ = image(&mut e, dc, 0, true);
    assert_eq!(e.node_cache_counters().disk_reads, reads + 1, "the precached frame read in another process");
    assert_eq!(e.node_cache_status(dc, (5, 7)).map(|s| (s.cached, s.full)), Some((3, 3)));

    adam_engine::node_cache::clear(&cache);
    assert!(entries(&cache).is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}
