//! A DiskCache below a TimeOffset, FrameHold, Retime or TemporalSmooth: a plate frame they show at another frame,
//! rendered again on disk, gives another key (the key held the Reads' files at the frame rendered
//! only, so the cache went on serving the old image). Through `gear-comp`'s own entry, with the
//! cache in this test's folder. Engine with a graphics card; skipped without one.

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

/// Red of the first pixel of an 8-bit PNG.
fn red(path: &Path) -> u8 {
    let dec = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(path).unwrap()));
    let mut r = dec.read_info().unwrap();
    let mut buf = vec![0; r.output_buffer_size().unwrap()];
    r.next_frame(&mut buf).unwrap();
    buf[0]
}

#[test]
fn disk_cache_follows_the_frames_time_nodes_show() {
    if adam_render::headless_engine(256).is_err() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("adam_dc_time_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // (this test binary's own folder: the user's is never touched)
    std::env::set_var("GEAR_COMP_NODE_CACHE", dir.join("nodes"));
    std::env::set_var("GEAR_COMP_NODE_CACHE_GB", "1");
    for f in 1001..=1006 {
        png(&dir.join(format!("plate.{f}.png")), (f - 1000) as u8 * 10);
    }
    let d = dir.to_string_lossy().replace('\\', "/");
    let p = "(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)";
    let node = |name: &str, kind: &str, input: Option<usize>, uid: usize| {
        let inputs = input.map(|i| format!("Some({i})")).unwrap_or_default();
        format!("Some((name: \"{name}\", kind: {kind}, inputs: [{inputs}], params: {p}, disabled: false, pos: (0.0, {}.0), thumb: false, hide_input: false, uid: {uid})),\n", uid * 100)
    };
    // frame 1005 shows plate frame 1003 through each time node
    let times = [
        ("Offset", "TimeOffset(offset: 2)"),
        ("Hold", "FrameHold((frame: 1003.0, first_of_input: false, increment: 0.0))"),
        ("Retime", "Retime((timing: \"speed\", speed: 0.5, start: 1001, input_frame: 1.0, method: \"nearest\", filter: \"Cubic\", detail: 960))"),
        // (every frame counted as much, whatever it shows)
        ("Smooth", "TemporalSmooth((radius: 2, tolerance: 1000.0, follow_motion: false))"),
    ];
    let mut nodes = node("Read1", &format!("Read(source: 0, path: \"{d}/plate.####.png\")"), None, 1);
    for (k, (name, kind)) in times.iter().enumerate() {
        let base = 1 + k * 3;
        nodes += &node(name, kind, Some(0), 10 + k * 3);
        nodes += &node(&format!("Cache{name}"), "DiskCache((bypass: false, all_layers: false))", Some(base), 11 + k * 3);
        nodes += &node(&format!("Write{name}"), &format!("Write(path: \"{d}/{name}.####.png\", format: \"png8\", display: \"\", view: \"\")"), Some(base + 1), 12 + k * 3);
    }
    let scene = dir.join("shot.adam");
    std::fs::write(&scene, format!("(format_version: 1, nodes: [\n{nodes}], viewer: (Some(0), None, None, None), viewer_active: 0, viewer_locked: (false, false, false, false), fps: 24.0, in_out: None, anim_range: None, notes: [], annotations: [])\n")).unwrap();
    let args: Vec<String> = ["--scene", &scene.to_string_lossy(), "--frames", "1005", "--pool", "256"].iter().map(|s| s.to_string()).collect();
    assert_eq!(adam_render::farm::run(&args), 0);
    let before: Vec<u8> = times.iter().map(|(name, _)| red(&dir.join(format!("{name}.1005.png")))).collect();
    // plate frame 1003 rendered again (another size of file is not needed: its time differs)
    png(&dir.join("plate.1003.png"), 200);
    let later = std::time::SystemTime::now() + std::time::Duration::from_secs(5);
    std::fs::File::options().write(true).open(dir.join("plate.1003.png")).unwrap().set_modified(later).unwrap();
    assert_eq!(adam_render::farm::run(&args), 0);
    for ((name, _), b) in times.iter().zip(before) {
        let a = red(&dir.join(format!("{name}.1005.png")));
        assert!(a > b, "{name}: frame 1005 still shows the old plate frame 1003 ({b} -> {a})");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
