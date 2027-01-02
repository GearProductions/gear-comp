//! A DiskCache below a VectorGenerator: the motion at a frame is worked out from the plate frames
//! before and after it, so one of them rendered again on disk gives another key (the key held the
//! Reads' files at the frame rendered only, so a new process went on serving the old vectors).
//! A frame further away changes nothing. Through `gear-comp`'s own entry, with the cache in this
//! test's folder. Engine with a graphics card; skipped without one.

use std::path::Path;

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

/// Rendered again, with a later time on disk.
fn render_again(path: &Path, v: u8) {
    png(path, v);
    let later = std::time::SystemTime::now() + std::time::Duration::from_secs(5);
    std::fs::File::options().write(true).open(path).unwrap().set_modified(later).unwrap();
}

/// Images the cache holds (its top folder).
fn cached(dir: &Path) -> usize {
    std::fs::read_dir(dir).map_or(0, |r| r.flatten().filter(|e| e.path().is_file()).count())
}

#[test]
fn disk_cache_follows_the_frames_a_vector_generator_reads() {
    if adam_render::headless_engine(256).is_err() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("adam_dc_vectors_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // (this test binary's own folder: the user's is never touched)
    let nodes = dir.join("nodes");
    std::env::set_var("GEAR_COMP_NODE_CACHE", &nodes);
    std::env::set_var("GEAR_COMP_NODE_CACHE_GB", "1");
    for f in 1001..=1008 {
        png(&dir.join(format!("plate.{f}.png")), (f - 1000) as u8 * 10);
    }
    let d = dir.to_string_lossy().replace('\\', "/");
    let p = "(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)";
    let node = |name: &str, kind: &str, input: Option<usize>, uid: usize| {
        let inputs = input.map(|i| format!("Some({i})")).unwrap_or_default();
        format!("Some((name: \"{name}\", kind: {kind}, inputs: [{inputs}], params: {p}, disabled: false, pos: (0.0, {}.0), thumb: false, hide_input: false, uid: {uid})),\n", uid * 100)
    };
    let mut all = node("Read1", &format!("Read(source: 0, path: \"{d}/plate.####.png\")"), None, 1);
    all += &node("Vectors", "VectorGenerator((detail: 960))", Some(0), 2);
    all += &node("Cache", "DiskCache((bypass: false, all_layers: false))", Some(1), 3);
    all += &node("Write", &format!("Write(path: \"{d}/out.####.png\", format: \"png8\", display: \"\", view: \"\")"), Some(2), 4);
    let scene = dir.join("shot.adam");
    std::fs::write(&scene, format!("(format_version: 1, nodes: [\n{all}], viewer: (Some(0), None, None, None), viewer_active: 0, viewer_locked: (false, false, false, false), fps: 24.0, in_out: None, anim_range: None, notes: [], annotations: [])\n")).unwrap();
    let args: Vec<String> = ["--scene", &scene.to_string_lossy(), "--frames", "1005", "--pool", "256"].iter().map(|s| s.to_string()).collect();
    assert_eq!(adam_render::farm::run(&args), 0);
    let first = cached(&nodes);
    assert!(first > 0, "the cache keeps frame 1005");
    // a frame the motion at 1005 does not read: the same key, nothing new
    render_again(&dir.join("plate.1002.png"), 220);
    assert_eq!(adam_render::farm::run(&args), 0);
    assert_eq!(cached(&nodes), first, "plate frame 1002 is not read at 1005");
    // the next frame, which the motion at 1005 is worked out from: a new key
    render_again(&dir.join("plate.1006.png"), 200);
    assert_eq!(adam_render::farm::run(&args), 0);
    assert!(cached(&nodes) > first, "plate frame 1006 rendered again: frame 1005 still keyed by the old one");
    let _ = std::fs::remove_dir_all(&dir);
}
