//! Sequence Reads on a real folder: frame notations, relative paths and variables, the frame
//! range settings and what shows for a missing frame (engine with a graphics card; skipped
//! without one).

use adam_engine::{Engine, MissingFrame, NodeKind, OutOfRange};
use std::path::{Path, PathBuf};

fn png(path: &Path, v: u8) {
    let mut buf = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut buf, 4, 2);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut w = enc.write_header().unwrap();
        w.write_image_data(&[v; 4 * 2 * 3]).unwrap();
    }
    std::fs::write(path, &buf).unwrap();
}

/// Folder with `plate.####.png` frames 1 2 4 5 9 (gaps at 3, 6-8) and `short.####.png` 1..3.
fn folder(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("adam_read_frames_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for f in [1, 2, 4, 5, 9] {
        png(&dir.join(format!("plate.{f:04}.png")), f as u8 * 10);
    }
    for f in 1..=3 {
        png(&dir.join(format!("short.{f:04}.png")), f as u8);
    }
    dir
}

/// Frame of the files Read `id` shows at frame `f` ("black" for a stand-in).
fn shown(e: &mut Engine, id: usize, f: i32) -> String {
    e.set_frame(f);
    let Some(NodeKind::Read { source, .. }) = e.graph.get(id).map(|n| n.kind.clone()) else { panic!("not a Read") };
    let s = &e.sources[source];
    if s.is_missing() {
        return "black".into();
    }
    let name = s.name.replace('\\', "/");
    let num = name.rsplit('.').nth(1).unwrap_or("");
    num.trim_start_matches('0').to_string()
}

fn set(e: &mut Engine, id: usize, change: impl FnOnce(&mut MissingFrame, &mut Option<i32>, &mut Option<i32>, &mut OutOfRange, &mut OutOfRange, &mut i32)) {
    if let Some(NodeKind::Read { on_missing, first, last, before, after, frame_offset, .. }) = e.graph.get_mut(id).map(|n| &mut n.kind) {
        change(on_missing, first, last, before, after, frame_offset);
    }
}

#[test]
fn missing_frame_rules() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = folder("missing");
    let d = dir.to_string_lossy().replace('\\', "/");
    let id = e.graph.add("Read1", NodeKind::read(0, format!("{d}/plate.####.png")), vec![], [0.0, 0.0]);
    e.resolve_reads();
    assert_eq!(e.frame_range(), Some((1, 9)));
    // hold (default, as before): the frame before; the Read is marked, the frame is no error
    assert_eq!(shown(&mut e, id, 2), "2");
    assert!(e.missing_reads.is_empty() && e.frame_errors.is_empty());
    assert_eq!(shown(&mut e, id, 3), "2");
    assert!(e.missing_reads[&id].contains("frame 3 missing"), "{:?}", e.missing_reads);
    assert!(e.frame_errors.is_empty());
    assert_eq!(shown(&mut e, id, 8), "5");
    // nearest
    set(&mut e, id, |m, _, _, _, _, _| *m = MissingFrame::Nearest);
    assert_eq!((shown(&mut e, id, 3), shown(&mut e, id, 7), shown(&mut e, id, 8)), ("2".into(), "5".into(), "9".into()));
    // black: a stand-in, still no error
    set(&mut e, id, |m, _, _, _, _, _| *m = MissingFrame::Black);
    assert_eq!(shown(&mut e, id, 3), "black");
    assert!(e.frame_errors.is_empty() && e.missing_reads.contains_key(&id));
    // error: black, and the frame is an error (a farm render fails); the next frame is fine
    set(&mut e, id, |m, _, _, _, _, _| *m = MissingFrame::Error);
    assert_eq!(shown(&mut e, id, 3), "black");
    assert_eq!(e.frame_errors.len(), 1);
    assert_eq!(e.frame_errors[0].0, id);
    assert_eq!(shown(&mut e, id, 4), "4");
    assert!(e.frame_errors.is_empty() && e.missing_reads.is_empty());
    // the frames for the read-ahead: the substitute, never a missing file
    set(&mut e, id, |m, _, _, _, _, _| *m = MissingFrame::Hold);
    let plan: Vec<String> = e.prefetch_plan(&[2, 3]).into_iter().map(|(p, _)| p.replace('\\', "/")).collect();
    assert_eq!(plan, vec![format!("{d}/plate.0002.png"), format!("{d}/plate.0002.png")]);
    let _ = std::fs::remove_dir_all(&dir);
}

/// An EXR frame cut short (its headers whole: it opens, its pixels then read black) is a frame
/// that does not read: held or taken from the nearest as a damaged PNG is, black by the black rule.
#[test]
fn an_exr_frame_cut_short_follows_the_rule() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = std::env::temp_dir().join(format!("adam_read_frames_exr_cut_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for f in 1..=4 {
        let v = f as f32 / 10.0;
        exr::prelude::write_rgba_file(dir.join(format!("plate.{f:04}.exr")), 64, 48, |_, _| (v, v, v, 1.0f32)).unwrap();
    }
    let cut = dir.join("plate.0003.exr");
    let bytes = std::fs::read(&cut).unwrap();
    std::fs::write(&cut, &bytes[..bytes.len() * 2 / 3]).unwrap();
    let d = dir.to_string_lossy().replace('\\', "/");
    let id = e.graph.add("Read1", NodeKind::read(0, format!("{d}/plate.####.exr")), vec![], [0.0, 0.0]);
    e.resolve_reads();
    assert_eq!([2, 3, 4].map(|f| shown(&mut e, id, f)), ["2", "2", "4"]);
    assert!(e.missing_reads.is_empty());
    e.set_frame(3);
    assert!(e.missing_reads.get(&id).is_some_and(|m| m.contains("cut short")), "{:?}", e.missing_reads);
    set(&mut e, id, |m, _, _, _, _, _| *m = MissingFrame::Black);
    assert_eq!(shown(&mut e, id, 3), "black");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A Read set to black outside its range: the black frame is what was asked for, so a farm
/// render (`missing_inputs`) has nothing missing there; a frame missing inside the range, a
/// sequence with no file and a missing still stay missing inputs.
#[test]
fn black_outside_the_range_is_not_a_missing_input() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = folder("black_rule");
    let d = dir.to_string_lossy().replace('\\', "/");
    let id = e.graph.add("Read1", NodeKind::read(0, format!("{d}/short.####.png")), vec![], [0.0, 0.0]);
    let grade = e.graph.add("Grade1", NodeKind::Grade, vec![Some(id), None], [0.0, 0.0]);
    e.resolve_reads();
    set(&mut e, id, |_, _, _, b, a, _| (*b, *a) = (OutOfRange::Black, OutOfRange::Black));
    for f in [0, 4, 100] {
        assert_eq!(shown(&mut e, id, f), "black");
        assert_eq!(e.missing_inputs(grade), Vec::<String>::new(), "frame {f}");
    }
    assert_eq!(shown(&mut e, id, 2), "2");
    assert!(e.missing_inputs(grade).is_empty());
    // a frame missing inside the range (1..=5 asked, 4 and 5 are not there), shown black by the
    // missing-frame rule: still a missing input
    set(&mut e, id, |m, _, l, _, _, _| (*m, *l) = (MissingFrame::Black, Some(5)));
    e.forget_missing_frames();
    assert_eq!(shown(&mut e, id, 4), "black");
    assert!(e.missing_inputs(grade).iter().any(|m| m.ends_with("short.0004.png")), "{:?}", e.missing_inputs(grade));
    // and outside that range again: nothing missing
    e.forget_missing_frames();
    assert_eq!(shown(&mut e, id, 9), "black");
    assert!(e.missing_inputs(grade).is_empty());
    // a sequence without a single file, black outside the range it has none of: missing
    let none = e.graph.add("Read2", NodeKind::read(0, format!("{d}/nothing.####.png")), vec![], [0.0, 0.0]);
    set(&mut e, none, |_, _, _, b, a, _| (*b, *a) = (OutOfRange::Black, OutOfRange::Black));
    e.resolve_reads();
    e.forget_missing_frames();
    e.set_frame(9);
    assert!(!e.missing_inputs(none).is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

/// A sequence frame shown black (outside the range by the Read's rule, or missing with the
/// missing-frame rule black) is black in the format of the files: the stand-in was 256 x 256, so a
/// render wrote frames of that size there, and a TimeOffset showing that frame from one inside the
/// range found no tile past 256 pixels (the render stopped: "not enough video memory").
#[test]
fn a_black_frame_keeps_the_format_of_the_files() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = std::env::temp_dir().join(format!("adam_read_frames_format_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // 300 x 20, grey 200, frames 1 2 4 (3 missing)
    for f in [1, 2, 4] {
        let mut buf = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut buf, 300, 20);
            enc.set_color(png::ColorType::Rgb);
            enc.set_depth(png::BitDepth::Eight);
            enc.write_header().unwrap().write_image_data(&[200; 300 * 20 * 3]).unwrap();
        }
        std::fs::write(dir.join(format!("wide.{f:04}.png")), &buf).unwrap();
    }
    let d = dir.to_string_lossy().replace('\\', "/");
    let id = e.graph.add("Read1", NodeKind::read(0, format!("{d}/wide.####.png")), vec![], [0.0, 0.0]);
    e.resolve_reads();
    set(&mut e, id, |m, _, _, b, a, _| (*m, *b, *a) = (MissingFrame::Black, OutOfRange::Black, OutOfRange::Black));
    // before, inside (missing) and after the range: black, in the files' format
    for f in [0, 3, 5, -1000] {
        assert_eq!(shown(&mut e, id, f), "black", "frame {f}");
        assert_eq!(e.graph.size(id, &e.sources), (300, 20), "frame {f}");
        e.graph.rehash(&e.sources);
        let (w, h, px, missing) = e.read_pixels_with(id, adam_engine::RGBA, [0, 0, 300, 20], false);
        assert_eq!(missing, 0);
        assert_eq!((w, h, px.len()), (300, 20, 6000));
        assert!(px.iter().all(|p| *p == [0.0; 4]), "frame {f}");
        // No full-resolution buffer left behind for each missing file, even
        // after requesting tiles at a reduced level.
        let tile = adam_core::TileCoord { tx: 0, ty: 0 };
        e.begin_frame();
        let half = e.eval(id, adam_engine::RGBA, 1, &[tile]);
        e.end_frame();
        assert_ne!(half[0], adam_engine::NO_TILE);
        let words = e.read_tiles_half(&half);
        assert!(!words[0].is_empty() && words[0].iter().all(|&x| x == 0));
        // (and the window has nothing to wait for before it shows a node)
        for i in 0..e.sources.len() {
            e.preload_source(i);
            assert!(!e.sources[i].is_missing() || e.preload_layers(i).is_empty(), "frame {f}");
        }
        assert!(e.sources.iter().filter(|s| s.is_missing()).all(|s| !s.is_loaded(0)), "frame {f}");
    }
    assert_eq!(shown(&mut e, id, 2), "2");
    // a TimeOffset of 1 at frame 1 shows the Read's frame 0, black: every pixel of the format is there
    let t = e.graph.add("TimeOffset1", NodeKind::TimeOffset { offset: 1 }, vec![Some(id)], [0.0, 100.0]);
    e.set_frame(1);
    e.graph.rehash(&e.sources);
    assert_eq!(e.graph.size(t, &e.sources), (300, 20));
    let (w, h, px) = e.read_pixels(t, adam_engine::RGBA, 0, 0, 300, 20);
    assert_eq!((w, h, px.len()), (300, 20, 6000));
    assert!(px.iter().all(|p| *p == [0.0; 4]), "{:?}", px.iter().find(|p| **p != [0.0; 4]));
    // (the Read itself at frame 1 shows its file)
    let (_, _, px) = e.read_pixels(id, adam_engine::RGBA, 290, 10, 291, 11);
    assert!(px[0][0] > 0.1, "{:?}", px[0]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn frame_range_settings() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = folder("range");
    let d = dir.to_string_lossy().replace('\\', "/");
    let id = e.graph.add("Read1", NodeKind::read(0, format!("{d}/short.####.png")), vec![], [0.0, 0.0]);
    e.resolve_reads();
    assert_eq!(e.frame_range(), Some((1, 3)));
    // hold outside the range (as before)
    assert_eq!((shown(&mut e, id, -5), shown(&mut e, id, 7)), ("1".into(), "3".into()));
    set(&mut e, id, |_, _, _, b, a, _| (*b, *a) = (OutOfRange::Black, OutOfRange::Loop));
    assert_eq!(shown(&mut e, id, 0), "black");
    assert!(e.missing_reads.is_empty(), "black outside the range is not a missing frame");
    assert_eq!((shown(&mut e, id, 4), shown(&mut e, id, 6)), ("1".into(), "3".into()));
    set(&mut e, id, |_, _, _, _, a, _| *a = OutOfRange::Bounce);
    assert_eq!((shown(&mut e, id, 4), shown(&mut e, id, 5), shown(&mut e, id, 6)), ("2".into(), "1".into(), "2".into()));
    // offset: timeline frame f shows file frame f − 100
    set(&mut e, id, |_, _, _, b, a, o| (*b, *a, *o) = (OutOfRange::Hold, OutOfRange::Hold, 100));
    assert_eq!(e.frame_range(), Some((101, 103)));
    assert_eq!(shown(&mut e, id, 102), "2");
    // first / last: a shorter range of the files
    set(&mut e, id, |_, f, l, _, _, o| (*f, *l, *o) = (Some(2), Some(2), 0));
    assert_eq!(e.frame_range(), Some((2, 2)));
    assert_eq!((shown(&mut e, id, 1), shown(&mut e, id, 3)), ("2".into(), "2".into()));
    // the range of the Read in the scene file, without a single file
    set(&mut e, id, |_, f, l, _, _, _| (*f, *l) = (Some(10), Some(20)));
    assert_eq!(e.frame_range(), Some((10, 20)));
    assert_eq!(shown(&mut e, id, 12), "3", "missing frame 12: the frame before");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A frame offset typed near the 32-bit limits: the frame of the files is counted without
/// wrapping around, so a frame far after the range is not taken for one before it.
#[test]
fn frame_offset_near_the_limits() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = folder("offset_limits");
    let d = dir.to_string_lossy().replace('\\', "/");
    let id = e.graph.add("Read1", NodeKind::read(0, format!("{d}/short.####.png")), vec![], [0.0, 0.0]);
    e.resolve_reads();
    // black before the range, the last frame held after it
    set(&mut e, id, |_, _, _, b, a, o| (*b, *a, *o) = (OutOfRange::Black, OutOfRange::Hold, i32::MIN));
    // frame 5 shows file frame 5 + 2^31: far after the range
    assert_eq!(shown(&mut e, id, 5), "3");
    assert_eq!(shown(&mut e, id, i32::MAX), "3");
    // the other way: frame -5 shows file frame -5 - (2^31 - 1), far before the range
    set(&mut e, id, |_, _, _, _, _, o| *o = i32::MAX);
    assert_eq!(shown(&mut e, id, -5), "black");
    assert_eq!(shown(&mut e, id, i32::MIN), "black");
    // ordinary offsets as before
    set(&mut e, id, |_, _, _, _, _, o| *o = -2);
    assert_eq!((shown(&mut e, id, -1), shown(&mut e, id, 0), shown(&mut e, id, 1), shown(&mut e, id, 2)), ("1".into(), "2".into(), "3".into(), "3".into()));
    assert_eq!(shown(&mut e, id, -2), "black");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn notations_relative_paths_and_variables() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = folder("notations");
    let d = dir.to_string_lossy().replace('\\', "/");
    // a scene in the folder: paths relative to it
    e.scene_name = format!("{d}/shot_v001.adam");
    std::env::set_var("GEAR_COMP_TEST_PLATES", &d);
    let paths = ["./plate.%04d.png", "plate.$F4.png", "../{name}/plate.@@@@.png", "${GEAR_COMP_TEST_PLATES}/plate.####.png", "$GEAR_COMP_TEST_PLATES/short.%d.png"];
    let name = dir.file_name().unwrap().to_string_lossy().to_string();
    let ids: Vec<usize> = paths.iter().map(|p| e.graph.add("Read", NodeKind::read(0, p.replace("{name}", &name)), vec![], [0.0, 0.0])).collect();
    // (only the unpadded one finds nothing)
    assert_eq!(e.resolve_reads().len(), 1);
    for &id in &ids[..4] {
        assert_eq!(shown(&mut e, id, 4), "4");
    }
    // `%d` without padding: short.1.png… do not exist, the padded ones are another sequence
    assert!(e.missing_reads.contains_key(&ids[4]));
    // the scene keeps its paths as written
    assert!(matches!(&e.graph.get(ids[0]).unwrap().kind, NodeKind::Read { path, .. } if path == "./plate.%04d.png"));
    // a still image path that does not exist: missing, and an error with "error"
    let still = e.graph.add("Still", NodeKind::read(0, "./nothing.png"), vec![], [0.0, 0.0]);
    set(&mut e, still, |m, _, _, _, _, _| *m = MissingFrame::Error);
    assert_eq!(e.resolve_reads().len(), 2);
    assert!(e.missing_reads.contains_key(&still));
    assert!(e.frame_errors.iter().any(|(n, _)| *n == still));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Space (setting 0 code) of the source Read `id` points to, and that source.
fn read_space(e: &Engine, id: usize) -> (usize, Option<adam_engine::image_io::InputSpace>) {
    let Some(NodeKind::Read { source, .. }) = e.graph.get(id).map(|n| n.kind.clone()) else { panic!("not a Read") };
    (source, e.sources[source].image_space.map(|s| s.0))
}

#[test]
fn reads_of_one_file_keep_their_own_colour_space() {
    use adam_engine::image_io::InputSpace;
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = folder("spaces");
    let p = dir.join("plate.0001.png").to_string_lossy().replace('\\', "/");
    // three Reads of one image: two in one space, the one in between in another (the last one
    // resolved used to rewrite the shared decoding for all of them)
    let mut read = |name: &str, code: f32| {
        let id = e.graph.add(name, NodeKind::read(0, p.clone()), vec![], [0.0, 0.0]);
        e.graph.get_mut(id).unwrap().params[0] = code;
        id
    };
    let (a, b, c) = (read("A", 10.0), read("B", 11.0), read("C", 10.0));
    e.resolve_reads();
    let (sa, sb, sc) = (read_space(&e, a), read_space(&e, b), read_space(&e, c));
    assert_eq!(sa.1, Some(InputSpace::OutputAcesRec709));
    assert_eq!(sb.1, Some(InputSpace::OutputAcesSrgb));
    assert_eq!(sa, sc, "same file, same space: one source");
    assert_ne!(sa.0, sb.0, "same file, other space: its own source");
    // B switched to A's space: it joins A's source, A keeps its space
    e.graph.get_mut(b).unwrap().params[0] = 10.0;
    e.reattach_read(b).unwrap();
    assert_eq!(read_space(&e, b), sa);
    assert_eq!(read_space(&e, a), sa);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A still image saved again under the same name (a new export), then opened in a new Read:
/// the new Read gets the new picture, not the source of the old one; the old Read keeps its
/// own until Reload (#74, #75).
#[test]
fn new_read_of_an_image_saved_again() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = std::env::temp_dir().join(format!("adam_read_again_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("still.png");
    png(&file, 10);
    let (a, _) = e.read_file(&file).unwrap();
    assert_eq!(e.read_file(&file).unwrap().0, a, "unchanged file: its source is reused");
    // saved again, wider
    let mut buf = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut buf, 8, 2);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        enc.write_header().unwrap().write_image_data(&[200; 8 * 2 * 3]).unwrap();
    }
    std::fs::write(&file, &buf).unwrap();
    let (b, _) = e.read_file(&file).unwrap();
    assert_ne!(a, b);
    assert_eq!((e.sources[a].width, e.sources[b].width), (4, 8));
    assert_eq!(e.read_file(&file).unwrap().0, b, "the new source is reused afterwards");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_camera_clip_no_add_on_reads_says_what_is_missing() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = folder("addon");
    let path = format!("{}/A001_C002.braw", dir.to_string_lossy().replace('\\', "/"));
    std::fs::write(&path, b"not read without its add-on").unwrap();
    // (a machine with an add-on that reads it: nothing to say)
    if adam_engine::clip_summary(&path).is_ok() {
        return;
    }
    let id = e.graph.add("Read1", NodeKind::read(0, path.clone()), vec![], [0.0, 0.0]);
    e.resolve_reads();
    e.set_frame(1);
    let said = e.missing_reads.get(&id).cloned().unwrap_or_default();
    assert!(said.contains("Blackmagic RAW is read by a format add-on"), "{said}");
    assert!(!said.contains("no frame found"), "{said}");
}

/// Two damaged frames in a row (a farm that stopped mid-write): a missing or unreadable frame
/// held or taken from the nearest shows a frame that reads, not black because the first frame
/// the rule picked does not read either.
#[test]
fn hold_past_two_unreadable_frames() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = std::env::temp_dir().join(format!("adam_read_frames_damaged_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for f in [1, 2, 4, 7] {
        png(&dir.join(format!("plate.{f:04}.png")), f as u8 * 10);
    }
    std::fs::write(dir.join("plate.0005.png"), b"not a png").unwrap();
    std::fs::write(dir.join("plate.0006.png"), b"").unwrap();
    let d = dir.to_string_lossy().replace('\\', "/");
    let id = e.graph.add("Read1", NodeKind::read(0, format!("{d}/plate.####.png")), vec![], [0.0, 0.0]);
    e.resolve_reads();
    // hold: 5 shows 4; 6 held 5, which does not read: 4 (it showed black)
    assert_eq!([3, 5, 6].map(|f| shown(&mut e, id, f)), ["2", "4", "4"]);
    // nearest: 6 is as near 5 as 7, 5 does not read: 7
    set(&mut e, id, |m, _, _, _, _, _| *m = MissingFrame::Nearest);
    assert_eq!([5, 6].map(|f| shown(&mut e, id, f)), ["4", "7"]);
    // black stays black
    set(&mut e, id, |m, _, _, _, _, _| *m = MissingFrame::Black);
    assert_eq!(shown(&mut e, id, 6), "black");
    let _ = std::fs::remove_dir_all(&dir);
}
