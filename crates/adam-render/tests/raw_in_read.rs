//! A Read that develops its camera RAW itself gives, pixel for pixel, what the same Read left
//! undeveloped gives through a Raw node with the same settings (the scenes made before), at full
//! resolution and below it, for every development setting; a Raw node below a Read that already
//! develops lets the image through; the Read's size is the developed image's. On the processor
//! (the engine's own kernels): no graphics card is used.

use adam_engine::raw::RawParams;
use adam_core::{level_size, tile_grid, TileCoord};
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

fn set_raw(e: &mut Engine, id: usize, p: Option<RawParams>) {
    match e.graph.get_mut(id).map(|n| &mut n.kind) {
        Some(NodeKind::Read { raw, .. }) => *raw = p.map(Box::new),
        Some(NodeKind::Raw(rp)) => **rp = p.expect("a Raw node's settings"),
        _ => panic!("not a Read nor a Raw"),
    }
    // the source each Read's settings ask for (the Gear demosaicing or the engine's photosites)
    assert!(e.settle_raw_reads().is_empty());
    e.graph.rehash(&e.sources);
}

fn dir() -> PathBuf {
    let d = std::env::temp_dir().join(format!("adam_raw_in_read_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn a_read_that_develops_gives_what_a_raw_node_gives() {
    // the engine's own kernels (the farm on the processor), then with GEAR_COMP_TEST_NATIVE=full the
    // shaders too (as on a graphics card, through the processor's Vulkan)
    let full = std::env::var("GEAR_COMP_TEST_NATIVE").as_deref() == Ok("full");
    for native in if full { &["1", "0"][..] } else { &["1"][..] } {
        std::env::set_var("GEAR_COMP_NATIVE", native);
        same_pixels();
    }
}

fn same_pixels() {
    let (mut e, gpu) = match adam_render::headless_engine_on(Some(512), Some("cpu")) {
        Ok((e, _, gpu)) => (e, gpu),
        Err(err) => {
            eprintln!("skipped: {err}");
            return;
        }
    };
    assert!(gpu.contains("processor"), "{gpu}");
    eprintln!("on {gpu}, GEAR_COMP_NATIVE={}", std::env::var("GEAR_COMP_NATIVE").unwrap_or_default());
    let d = dir();
    let file = d.join("shot.dng");
    let (w, h) = (300usize, 200usize);
    write_dng(&file, w, h);
    // the RAW library (gear_raw) is shipped beside the program: without it here, nothing to compare
    let (src, keep) = match e.read_file_as(&file, false) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("skipped: {err:#}");
            let _ = std::fs::remove_dir_all(&d);
            return;
        }
    };
    // before: a Read left undeveloped, a Raw node below it
    let old_read = e.graph.add("Read1", NodeKind::read(src, keep.clone()), vec![], [0.0, 0.0]);
    let raw_node = e.graph.add("Raw1", NodeKind::Raw(Box::default()), vec![Some(old_read)], [0.0, 100.0]);
    // (as a scene made before opens: the engine's own photosites for that Read)
    e.reattach_raw_read(old_read).unwrap();
    // now: the Read develops it itself
    let read = e.graph.add("Read2", NodeKind::read(src, keep), vec![], [200.0, 0.0]);
    e.settle_raw_read(read, false);
    assert!(matches!(e.graph.get(read).map(|n| &n.kind), Some(NodeKind::Read { raw: Some(_), .. })), "a new Read of a RAW develops it");
    e.graph.rehash(&e.sources);
    assert_eq!(e.graph.size(read, &e.sources), (w as u32, h as u32), "the developed size, not the quads'");
    assert_eq!(e.graph.size(old_read, &e.sources), ((w / 2) as u32, (h / 2) as u32), "an undeveloped Read keeps the quads' size");

    let rp = |demosaic: &str, highlights: &str, wb_mode: &str, exposure: f32| RawParams {
        demosaic: demosaic.into(),
        highlights: highlights.into(),
        wb_mode: wb_mode.into(),
        exposure,
        wb: [1.7, 1.0, 1.3],
        ..Default::default()
    };
    // the fast way on the Read: the engine's photosites, developed as the Raw node develops them
    for p in [rp("fast", "clip", "camera", 0.0), rp("fast", "clip", "camera", 0.7), rp("fast", "none", "custom", -0.5), rp("fast", "clip", "daylight", 1.2)] {
        set_raw(&mut e, raw_node, Some(p.clone()));
        set_raw(&mut e, read, Some(p.clone()));
        for level in [0, 1, 2] {
            let (size_a, a) = pixels(&mut e, raw_node, level);
            let (size_b, b) = pixels(&mut e, read, level);
            assert_eq!(size_a, size_b, "{p:?} level {level}");
            assert_eq!(a.len(), b.len(), "{p:?} level {level}");
            for (k, (ta, tb)) in a.iter().zip(&b).enumerate() {
                assert!(ta == tb, "{p:?} level {level}: tile {k} differs");
            }
        }
    }

    // a Raw node saved when there was another demosaicing develops as any Raw node does: the
    // quads, enlarged at full resolution
    let fast = rp("fast", "none", "custom", 0.3);
    set_raw(&mut e, raw_node, Some(RawParams { demosaic: "rcd".into(), ..fast.clone() }));
    let old = [pixels(&mut e, raw_node, 0), pixels(&mut e, raw_node, 1)];
    set_raw(&mut e, raw_node, Some(fast));
    assert!(old == [pixels(&mut e, raw_node, 0), pixels(&mut e, raw_node, 1)], "a Raw node develops the fast way whatever its demosaicing says");

    // a Raw node below a Read that already develops: the image passes through, developed once
    let below = e.graph.add("Raw2", NodeKind::Raw(Box::new(rp("fast", "none", "custom", 3.0))), vec![Some(read)], [200.0, 100.0]);
    e.graph.rehash(&e.sources);
    assert_eq!(e.graph.size(below, &e.sources), (w as u32, h as u32));
    assert_eq!(pixels(&mut e, below, 0).1, pixels(&mut e, read, 0).1, "the Raw node below lets the developed image through");
    assert!(e.raw_meta_of(below).is_none() && e.raw_meta_of(raw_node).is_some() && e.read_raw_meta(read).is_some());

    // a Read made before (raw undeveloped) whose file changes keeps its Raw node doing the work
    e.settle_raw_read(old_read, true);
    assert!(matches!(e.graph.get(old_read).map(|n| &n.kind), Some(NodeKind::Read { raw: None, .. })));
    let _ = std::fs::remove_dir_all(&d);
}
