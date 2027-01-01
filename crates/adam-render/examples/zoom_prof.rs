//! Opening a scene, then zooming in on a node, like the viewer, timed (diagnostics):
//! `zoom_prof scene.gcomp NODE [view_w view_h [pool_MB]]` → opening, caching of the viewed node, the
//! zoomed-out image, then the 100 % view at the centre: time and memory of each step.
//! NODE: a node's name, or its number in the scene. The views are computed as the viewer does
//! (`eval_fit`), and the thread that asks for them is the window's: `asking` is how long it holds it.
use adam_core::{level_size, tile_grid, TileCoord, TILE};
use adam_engine::{Graph, NodeKind, RGBA};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Memory of this process (working set, peak), in GB.
#[cfg(windows)]
fn mem() -> (f64, f64) {
    #[repr(C)]
    #[derive(Default)]
    struct Pmc {
        cb: u32,
        page_faults: u32,
        peak_ws: usize,
        ws: usize,
        a: usize,
        b: usize,
        c: usize,
        d: usize,
        pagefile: usize,
        peak_pagefile: usize,
    }
    #[link(name = "psapi")]
    extern "system" {
        fn GetProcessMemoryInfo(p: isize, c: *mut Pmc, cb: u32) -> i32;
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> isize;
    }
    let mut c = Pmc { cb: std::mem::size_of::<Pmc>() as u32, ..Default::default() };
    unsafe {
        GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb);
    }
    let g = (1u64 << 30) as f64;
    (c.ws as f64 / g, c.peak_ws as f64 / g)
}

/// Memory of this process (resident, peak), in GB: /proc on Linux, unknown elsewhere.
#[cfg(not(windows))]
fn mem() -> (f64, f64) {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let kb = |k: &str| s.lines().find(|l| l.starts_with(k)).and_then(|l| l[k.len()..].trim().trim_end_matches("kB").trim().parse::<f64>().ok()).unwrap_or(0.0);
    let g = (1u64 << 20) as f64;
    (kb("VmRSS:") / g, kb("VmHWM:") / g)
}

fn step(label: &str, t: Instant) {
    let (ws, peak) = mem();
    println!("{label:<40} {:>7.2} s   RAM {ws:>6.1} GB (peak {peak:.1})", t.elapsed().as_secs_f64());
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let vw: u32 = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(1920);
    let vh: u32 = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(1080);
    let (mut e, _, gpu) = adam_render::headless_engine(a.get(5).and_then(|v| v.parse().ok()).unwrap_or(8000))?;
    println!("GPU: {gpu}");
    e.view_scoped = true;

    let t = Instant::now();
    e.graph = Graph::load(&PathBuf::from(&a[1]))?;
    let mut reads: Vec<String> = e
        .graph
        .ids()
        .filter_map(|i| match e.graph.get(i).map(|n| &n.kind) {
            Some(NodeKind::Read { path, .. }) if !path.is_empty() && !adam_engine::is_timeline_read(path) => Some(path.clone()),
            _ => None,
        })
        .collect();
    reads.sort();
    reads.dedup();
    for p in &reads {
        let _ = e.source_for_path(Path::new(p));
    }
    for err in e.resolve_reads() {
        eprintln!("{err}");
    }
    let rs: Vec<usize> = e.graph.ids().filter(|&i| matches!(e.graph.get(i).map(|n| &n.kind), Some(NodeKind::Read { .. }))).collect();
    for r in rs {
        let n = e.graph.get(r).unwrap();
        if let NodeKind::Read { source, .. } = n.kind {
            if n.params[0] != 0.0 {
                let _ = e.set_image_space(source, adam_engine::image_io::InputSpace::from_code(n.params[0]));
            }
        }
    }
    step(&format!("opening ({} files)", reads.len()), t);

    let node = e.graph.ids().find(|&i| e.graph.get(i).is_some_and(|n| n.name == a[2]) || a[2].parse() == Ok(i)).expect("node not found");
    e.graph.set_viewed(Some(node));

    // caching of the viewed node (the viewer's "Caching" screen)
    let t = Instant::now();
    e.release_unviewed();
    let todo: Vec<usize> = (0..e.sources.len()).filter(|&i| !e.preload_layers(i).is_empty()).collect();
    for &i in &todo {
        e.preload_source(i);
    }
    step(&format!("caching ({} sources)", todo.len()), t);

    // what each image of the window pays, whatever it computes (the first time is longer)
    e.graph.rehash(&e.sources);
    let time = |what: &str, f: &mut dyn FnMut()| {
        let t = Instant::now();
        for _ in 0..20 {
            f();
        }
        println!("    {what}: {:.2} ms", t.elapsed().as_secs_f64() * 1000.0 / 20.0);
    };
    println!("{} nodes", e.graph.ids().count());
    time("rehash", &mut || e.graph.rehash(&e.sources));
    time("groups", &mut || e.graph.sync_groups());
    time("links", &mut || e.graph.sync_links());
    time("what depends on a sequence", &mut || drop(e.seq_dependent()));
    time("what is not decoded", &mut || drop(e.undecoded()));
    time("unreadable files", &mut || drop(e.unreadable_inputs(node)));
    let (w0, h0) = e.graph.size(node, &e.sources);
    println!("{}: {w0} x {h0}", a[2]);
    let fit = (0..8u32).find(|&l| level_size(w0, h0, l).0 <= vw).unwrap_or(7);
    let all = |level: u32| -> Vec<TileCoord> {
        let (w, h) = level_size(w0, h0, level);
        let (gx, gy) = tile_grid(w, h);
        (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect()
    };
    let run = |e: &mut adam_engine::Engine, level: u32, tiles: &[TileCoord], label: &str| {
        let t = Instant::now();
        e.graph.rehash(&e.sources);
        e.begin_frame();
        let r = e.eval_fit(node, RGBA, level, tiles);
        let st = e.stats;
        e.end_frame();
        let asking = t.elapsed();
        let _ = e.finish_work();
        step(&format!("{label} ({} tiles)", tiles.len()), t);
        // the picture's pixels in one number: the same whatever the size of the pool
        let sum = e.read_tiles_half(&r).iter().flatten().fold(0xcbf2_9ce4_8422_2325u64, |h, w| (h ^ *w as u64).wrapping_mul(0x0100_0000_01b3));
        println!(
            "    picture {sum:016x}, asking {:.2} s, {} jobs, {} uploads, {} hits, {} evictions, {} refused, {} missing, fit {:?}, pool {}/{}",
            asking.as_secs_f64(),
            st.jobs,
            st.uploads,
            st.cache_hits,
            st.evictions,
            st.out_of_memory,
            r.iter().filter(|x| x[0] == adam_engine::NONE).count(),
            e.last_fit,
            e.used_slots(),
            e.slots
        );
    };
    run(&mut e, fit, &all(fit), &format!("fitted view, level {fit}"));
    run(&mut e, fit, &all(fit), &format!("fitted view again, level {fit}"));
    // 100 %: the tiles of a viewer-sized window at the centre
    for level in (0..fit).rev() {
        let (w, h) = level_size(w0, h0, level);
        let ts = TILE;
        let (x0, y0) = ((w.saturating_sub(vw)) / 2 / ts, (h.saturating_sub(vh)) / 2 / ts);
        let (x1, y1) = (((w + vw) / 2).min(w).div_ceil(ts), ((h + vh) / 2).min(h).div_ceil(ts));
        let tiles: Vec<TileCoord> = (y0..y1).flat_map(|ty| (x0..x1).map(move |tx| TileCoord { tx, ty })).collect();
        run(&mut e, level, &tiles, &format!("zoom, level {level}"));
    }
    for s in &e.sources {
        let n = (0..s.layers.len()).filter(|&i| s.is_loaded(i)).count();
        if n > 0 {
            println!("  full resolution in RAM: {} ({n} layers)", s.name);
        }
    }
    Ok(())
}
