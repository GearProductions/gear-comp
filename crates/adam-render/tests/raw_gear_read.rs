//! A RAW opens as one Read that develops it with the Gear demosaicing (a Bayer DNG made here; with
//! GEAR_COMP_TEST_RAW_BAYER and GEAR_COMP_TEST_RAW, real Bayer and X-Trans files): its source is
//! the full-resolution picture held in memory, Deep Denoise is off until asked, choosing another
//! demosaicing points the Read to the engine's own photosites, and a scene opened again finds the
//! source its Reads ask for. On the processor (the engine's own kernels): no graphics card, so
//! Deep Denoise asked falls back to the classical demosaicing.

use adam_core::{level_size, tile_grid, TileCoord};
use adam_engine::raw::RawParams;
use adam_engine::raw_gear::GearOptions;
use adam_engine::{Engine, NodeKind, NONE, RGBA};
use std::path::{Path, PathBuf};

/// A small Bayer (RGGB) DNG of w × h: an edge pattern, gradients and a bright spot (clipped highlights).
fn write_dng(path: &Path, w: usize, h: usize) {
    let (black, white) = (256f32, 16383f32);
    let scene = |x: usize, y: usize| -> [f32; 3] {
        let (fx, fy) = (x as f32, y as f32);
        let edge = if (x / 37 + y / 29) % 2 == 0 { 0.7 } else { 0.15 };
        let spot = if (fx - 0.3 * w as f32).hypot(fy - 0.4 * h as f32) < 25.0 { 3.0 } else { 0.0 };
        [edge * (0.6 + 0.4 * (fx * 0.031).sin()) + spot, 0.2 + 0.5 * edge * (fy * 0.017).cos().abs() + spot, 0.1 + 0.6 * (fx / w as f32) + spot * 0.5]
    };
    let mut px: Vec<u8> = Vec::with_capacity(w * h * 2);
    for y in 0..h {
        for x in 0..w {
            let k = [[0, 1], [1, 2]][y % 2][x % 2];
            let v = (black + scene(x, y)[k] * (white - black)).min(white) as u16;
            px.extend_from_slice(&v.to_le_bytes());
        }
    }
    // TIFF entries: (tag, type, count, value bytes); written sorted, values over 4 bytes after the IFD
    let le16 = |v: &[u16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let le32 = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let srat = |v: &[f32]| v.iter().flat_map(|x| [((x * 10000.0).round() as i32 as u32), 10000]).collect::<Vec<u32>>();
    let mut e: Vec<(u16, u16, u32, Vec<u8>)> = vec![
        (254, 4, 1, le32(&[0])),
        (256, 4, 1, le32(&[w as u32])),
        (257, 4, 1, le32(&[h as u32])),
        (258, 3, 1, le16(&[16])),
        (259, 3, 1, le16(&[1])),
        (262, 3, 1, le16(&[32803])),
        (271, 2, 5, b"Gear\0".to_vec()),
        (272, 2, 5, b"Test\0".to_vec()),
        (273, 4, 1, le32(&[0])),
        (274, 3, 1, le16(&[1])),
        (277, 3, 1, le16(&[1])),
        (278, 4, 1, le32(&[h as u32])),
        (279, 4, 1, le32(&[(w * h * 2) as u32])),
        (284, 3, 1, le16(&[1])),
        (33421, 3, 2, le16(&[2, 2])),
        (33422, 1, 4, vec![0, 1, 1, 2]),
        (50706, 1, 4, vec![1, 4, 0, 0]),
        (50708, 2, 10, b"Gear Test\0".to_vec()),
        (50714, 4, 1, le32(&[black as u32])),
        (50717, 4, 1, le32(&[white as u32])),
        (50721, 10, 9, le32(&srat(&[0.72, -0.16, -0.06, -0.41, 1.22, 0.19, -0.09, 0.21, 0.63]))),
        (50728, 5, 3, le32(&srat(&[0.48, 1.0, 0.69]))),
        (50778, 3, 1, le16(&[21])),
    ];
    let ifd_len = 2 + 12 * e.len() + 4;
    let extra: usize = e.iter().map(|x| if x.3.len() > 4 { x.3.len() + x.3.len() % 2 } else { 0 }).sum();
    let data_off = 8 + ifd_len + extra;
    e.iter_mut().find(|x| x.0 == 273).unwrap().3 = le32(&[data_off as u32]);
    let mut f: Vec<u8> = b"II*\0".to_vec();
    f.extend_from_slice(&8u32.to_le_bytes());
    f.extend_from_slice(&(e.len() as u16).to_le_bytes());
    let mut more: Vec<u8> = Vec::new();
    for (tag, ty, n, v) in &e {
        f.extend_from_slice(&tag.to_le_bytes());
        f.extend_from_slice(&ty.to_le_bytes());
        f.extend_from_slice(&n.to_le_bytes());
        if v.len() <= 4 {
            let mut b = v.clone();
            b.resize(4, 0);
            f.extend_from_slice(&b);
        } else {
            f.extend_from_slice(&((8 + ifd_len + more.len()) as u32).to_le_bytes());
            more.extend_from_slice(v);
            if more.len() % 2 == 1 {
                more.push(0);
            }
        }
    }
    f.extend_from_slice(&0u32.to_le_bytes());
    f.extend_from_slice(&more);
    assert_eq!(f.len(), data_off);
    f.extend_from_slice(&px);
    std::fs::write(path, f).unwrap();
}

/// Every tile of node `n` at `level`, as stored (halves), from an empty cache.
fn pixels(e: &mut Engine, n: usize, level: u32) -> ((u32, u32), Vec<Vec<u32>>) {
    e.clear_cache();
    let (w, h) = e.graph.size(n, &e.sources);
    let (lw, lh) = level_size(w, h, level);
    let (tx, ty) = tile_grid(lw, lh);
    let coords: Vec<TileCoord> = (0..ty).flat_map(|y| (0..tx).map(move |x| TileCoord { tx: x, ty: y })).collect();
    e.begin_frame();
    let refs = e.eval(n, RGBA, level, &coords);
    e.end_frame();
    assert!(refs.iter().all(|r| r[0] != NONE), "every tile computed");
    let words = e.read_tiles_half(&refs.iter().map(|r| [r[0], NONE]).collect::<Vec<_>>());
    ((w, h), words)
}

fn raw_of(e: &Engine, id: usize) -> RawParams {
    match e.graph.get(id).map(|n| &n.kind) {
        Some(NodeKind::Read { raw: Some(rp), .. }) => (**rp).clone(),
        _ => panic!("not a Read that develops"),
    }
}

fn set_raw(e: &mut Engine, id: usize, f: impl FnOnce(&mut RawParams)) {
    if let Some(NodeKind::Read { raw: Some(rp), .. }) = e.graph.get_mut(id).map(|n| &mut n.kind) {
        f(rp);
    }
    e.graph.rehash(&e.sources);
    assert!(e.settle_raw_reads().is_empty());
}

fn source_of(e: &Engine, id: usize) -> usize {
    match e.graph.get(id).map(|n| &n.kind) {
        Some(NodeKind::Read { source, .. }) => *source,
        _ => panic!("not a Read"),
    }
}

/// A Read of `file` as the window makes one (opened, then settled). None: the RAW library is not
/// there.
fn open_read(e: &mut Engine, file: &Path) -> Option<usize> {
    let (src, keep) = match e.read_file_as(file, false) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("skipped: {err:#}");
            return None;
        }
    };
    let id = e.graph.add("Read1", NodeKind::read(src, keep), vec![], [0.0, 0.0]);
    e.settle_raw_read(id, false);
    e.graph.rehash(&e.sources);
    Some(id)
}

/// One Read, demosaiced by the Gear demosaicing, Deep Denoise off; then the fast way (the
/// engine's own photosites) and back; then Deep Denoise asked (no card here: the classical
/// picture).
fn one_read_with_gear(e: &mut Engine, file: &Path, check_pixels: bool) {
    let Some(read) = open_read(e, file) else { return };
    let rp = raw_of(e, read);
    assert_eq!(rp.demosaic, adam_engine::raw::GEAR, "a new Read develops with the Gear demosaicing");
    assert!(!rp.deep_denoise, "Deep Denoise is off until asked");
    assert!(rp.lateral_ca && rp.purple_fringe, "the lens corrected by default");
    let s = &e.sources[source_of(e, read)];
    let meta = s.raw.clone().expect("a RAW");
    eprintln!("{}: {} {}, {} x {}", file.display(), meta.make, meta.model, meta.width, meta.height);
    assert!(s.is_memory() && meta.linear, "the full-resolution picture, held in memory");
    assert_eq!(GearOptions::asked(s.file_stamp()), Some(GearOptions::default()));
    assert_eq!(e.read_raw_learnt(read), Some(false));
    assert_eq!(e.graph.size(read, &e.sources), (meta.width, meta.height));
    // one Read: no Raw node added, no other node
    assert_eq!(e.graph.ids().count(), 1);
    let gear = if check_pixels { Some(pixels(e, read, 1)) } else { None };

    // a demosaicing that is gone (a scene saved with it): the Gear one, the same source kept
    let before = e.sources.len();
    set_raw(e, read, |rp| rp.demosaic = "rcd".into());
    let s = &e.sources[source_of(e, read)];
    assert!(s.is_memory() && GearOptions::asked(s.file_stamp()) == Some(GearOptions::default()) && e.sources.len() == before);
    // the fast way: the engine's photosites, the Gear source given back (no other Read)
    set_raw(e, read, |rp| rp.demosaic = adam_engine::raw::FAST.into());
    let s = &e.sources[source_of(e, read)];
    assert!(!s.is_memory() && GearOptions::asked(s.file_stamp()).is_none());
    assert_eq!(e.sources.len(), before, "replaced, not kept beside");
    assert_eq!(e.read_raw_learnt(read), None);
    assert_eq!(e.graph.size(read, &e.sources), (meta.width, meta.height));
    let fast = if check_pixels { Some(pixels(e, read, 1)) } else { None };
    set_raw(e, read, |rp| rp.demosaic = adam_engine::raw::GEAR.into());
    assert!(e.sources[source_of(e, read)].is_memory());
    if let (Some(a), Some(b)) = (&gear, &fast) {
        assert_eq!(a.0, b.0, "the same size either way");
        assert_ne!(a.1, b.1, "the quads' picture, not the Gear demosaicing's");
        assert_eq!(&pixels(e, read, 1), a, "back to the Gear picture");
    }

    // Deep Denoise asked: on the processor the classical picture, said so (the network's card is
    // the process's: a test on a graphics card before this one lends it)
    set_raw(e, read, |rp| rp.deep_denoise = true);
    let s = &e.sources[source_of(e, read)];
    assert_eq!(GearOptions::asked(s.file_stamp()), Some(GearOptions { deep: true, ..Default::default() }));
    assert!(e.read_raw_learnt(read).is_some());

    // the scene saved and opened again: each Read finds the source it asks for
    let text = serde_json::to_string(&e.graph.get(read).unwrap().kind).unwrap();
    assert!(text.contains("deep_denoise") && !text.contains("lateral_ca"), "only what differs from the defaults is written: {text}");
    let kind: NodeKind = serde_json::from_str(&text).unwrap();
    let again = e.graph.add("Read2", kind, vec![], [0.0, 100.0]);
    if let Some(NodeKind::Read { source, .. }) = e.graph.get_mut(again).map(|n| &mut n.kind) {
        *source = usize::MAX;
    }
    assert!(e.resolve_reads().is_empty());
    assert_eq!(source_of(e, again), source_of(e, read), "the same picture, not opened again");
    e.graph.remove(again);
}

fn engine() -> Option<Engine> {
    match adam_render::headless_engine_on(Some(512), Some("cpu")) {
        Ok((e, _, _)) => Some(e),
        Err(err) => {
            eprintln!("skipped: {err}");
            None
        }
    }
}

#[test]
fn a_raw_opens_as_one_read_with_the_gear_demosaicing() {
    std::env::set_var("GEAR_COMP_NATIVE", "1");
    let Some(mut e) = engine() else { return };
    let d = std::env::temp_dir().join(format!("adam_raw_gear_read_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let file = d.join("shot.dng");
    write_dng(&file, 300, 200);
    one_read_with_gear(&mut e, &file, true);
    // with GEAR_COMP_TEST_NATIVE=full: the shader (through lavapipe) gives
    // what the engine's own kernel gives on the picture held as half floats
    if std::env::var("GEAR_COMP_TEST_NATIVE").as_deref() == Ok("full") {
        let mut of = |native: &str| {
            std::env::set_var("GEAR_COMP_NATIVE", native);
            let mut e = engine().expect("an engine");
            let read = open_read(&mut e, &file).expect("the Read");
            assert!(e.sources[source_of(&e, read)].is_memory());
            [pixels(&mut e, read, 0), pixels(&mut e, read, 1)]
        };
        let (native, shader) = (of("1"), of("0"));
        std::env::set_var("GEAR_COMP_NATIVE", "1");
        // inside the picture (the kernel's Rust writes the whole tile, the shader stops at the
        // picture's edge), to the rounding lavapipe's fused multiply-adds give: one half's last
        // bit, rarely
        let (mut n, mut off, mut worst) = (0usize, 0usize, 0i32);
        for (level, (a, b)) in native.iter().zip(&shader).enumerate() {
            assert_eq!(a.0, b.0);
            let (lw, lh) = level_size(a.0 .0, a.0 .1, level as u32);
            let (gx, _) = tile_grid(lw, lh);
            let t = adam_core::TILE;
            for (k, (ta, tb)) in a.1.iter().zip(&b.1).enumerate() {
                let (tx, ty) = (k as u32 % gx, k as u32 / gx);
                for (i, (wa, wb)) in ta.iter().zip(tb).enumerate() {
                    let p = i as u32 / 2;
                    if tx * t + p % t >= lw || ty * t + p / t >= lh {
                        continue;
                    }
                    for s in [0, 16] {
                        let d = ((wa >> s) & 0xffff) as i32 - ((wb >> s) & 0xffff) as i32;
                        n += 1;
                        off += (d != 0) as usize;
                        worst = worst.max(d.abs());
                    }
                }
            }
        }
        eprintln!("shader against the engine's kernel: {off} of {n} halves differ, by {worst} at most");
        assert!(worst <= 1 && off * 100 <= n, "{off} of {n} halves differ, by {worst} at most");
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// Real files: a Bayer one (GEAR_COMP_TEST_RAW_BAYER) and an X-Trans one (GEAR_COMP_TEST_RAW).
#[test]
#[ignore = "needs RAW files"]
fn real_bayer_and_xtrans_files_open_as_one_read() {
    std::env::set_var("GEAR_COMP_NATIVE", "1");
    for var in ["GEAR_COMP_TEST_RAW_BAYER", "GEAR_COMP_TEST_RAW"] {
        let Some(path) = std::env::var_os(var).map(PathBuf::from) else { continue };
        let Some(mut e) = engine() else { return };
        one_read_with_gear(&mut e, &path, false);
    }
}

/// Deep Denoise on the graphics card the engine runs on (a real file, GEAR_COMP_TEST_RAW_BAYER
/// or GEAR_COMP_TEST_RAW): turned on in the Read, the network makes the picture; the same size.
#[test]
#[ignore = "needs a RAW file and the graphics card"]
fn deep_denoise_on_the_engine_card() {
    let Some(path) = ["GEAR_COMP_TEST_RAW_BAYER", "GEAR_COMP_TEST_RAW"].iter().find_map(|v| std::env::var_os(v)).map(PathBuf::from) else { return };
    let mut e = match adam_render::headless_engine_on(Some(512), None) {
        Ok((e, _, gpu)) => {
            eprintln!("on {gpu}");
            e
        }
        Err(err) => {
            eprintln!("skipped: {err}");
            return;
        }
    };
    let Some(read) = open_read(&mut e, &path) else { return };
    assert_eq!(e.read_raw_learnt(read), Some(false), "off until asked");
    let size = e.graph.size(read, &e.sources);
    let t = std::time::Instant::now();
    set_raw(&mut e, read, |rp| rp.deep_denoise = true);
    eprintln!("Deep Denoise in {:.1} s", t.elapsed().as_secs_f32());
    assert_eq!(e.read_raw_learnt(read), Some(true), "the network made the picture");
    assert_eq!(e.graph.size(read, &e.sources), size);
}

/// Settled frame after frame, as the window does, until no demosaicing runs (at most `secs`).
fn settle_until_done(e: &mut Engine, secs: u64) {
    let t = std::time::Instant::now();
    loop {
        assert!(e.settle_raw_reads().is_empty());
        if !e.raw_jobs_pending() {
            return;
        }
        assert!(t.elapsed().as_secs() < secs, "the demosaicing did not end");
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

/// As in the window: the demosaicing on a thread of its own, the Read showing the engine's
/// photosites meanwhile, then its picture; a newer request supersedes the one under way; two
/// Reads of the same file asking the same share one demosaicing and one picture.
fn in_the_background(e: &mut Engine, file: &Path) {
    e.set_raw_async(true);
    let Some(read) = open_read(e, file) else { return };
    let s = &e.sources[source_of(e, read)];
    assert!(!s.is_memory() && GearOptions::asked(s.file_stamp()).is_none(), "the engine's photosites at once");
    assert!(e.raw_jobs_pending() && e.raw_job_of(read).is_some());
    let (w, h) = e.graph.size(read, &e.sources);
    // a second Read of the same file, the same settings: the same demosaicing
    let (src, keep) = e.read_file_as(file, false).unwrap();
    let other = e.graph.add("Read2", NodeKind::read(src, keep), vec![], [0.0, 100.0]);
    e.settle_raw_read(other, false);
    assert_eq!(e.raw_jobs().len(), 1, "one demosaicing for both");
    settle_until_done(e, 120);
    assert_eq!(source_of(e, read), source_of(e, other), "one picture for both");
    let s = &e.sources[source_of(e, read)];
    assert!(s.is_memory() && GearOptions::asked(s.file_stamp()) == Some(GearOptions::default()));
    assert_eq!(e.graph.size(read, &e.sources), (w, h));

    // Deep Denoise asked, then the lens left as it is before it ends: only the last is kept
    e.graph.remove(other);
    set_raw(e, read, |rp| rp.deep_denoise = true);
    set_raw(e, read, |rp| rp.lateral_ca = false);
    let last = GearOptions { lateral: false, purple: true, deep: true };
    assert_eq!(e.raw_jobs().len(), 1, "the older request called off");
    assert!(e.sources[source_of(e, read)].is_memory(), "the picture before, meanwhile");
    settle_until_done(e, 300);
    assert_eq!(GearOptions::asked(e.sources[source_of(e, read)].file_stamp()), Some(last));
    let n = e.sources.len();
    settle_until_done(e, 1);
    assert_eq!(e.sources.len(), n, "nothing opened again once settled");
}

#[test]
fn the_demosaicing_runs_in_the_background() {
    std::env::set_var("GEAR_COMP_NATIVE", "1");
    let Some(mut e) = engine() else { return };
    let d = std::env::temp_dir().join(format!("adam_raw_gear_bg_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let file = d.join("shot.dng");
    write_dng(&file, 300, 200);
    in_the_background(&mut e, &file);
    let _ = std::fs::remove_dir_all(&d);
}

/// The same on real files (GEAR_COMP_TEST_RAW_BAYER, GEAR_COMP_TEST_RAW).
#[test]
#[ignore = "needs RAW files"]
fn real_files_are_demosaiced_in_the_background() {
    std::env::set_var("GEAR_COMP_NATIVE", "1");
    for var in ["GEAR_COMP_TEST_RAW_BAYER", "GEAR_COMP_TEST_RAW"] {
        let Some(path) = std::env::var_os(var).map(PathBuf::from) else { continue };
        let Some(mut e) = engine() else { return };
        in_the_background(&mut e, &path);
    }
}
