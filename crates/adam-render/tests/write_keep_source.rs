//! A Write with "keep source where mask is 0" writes the original file's samples back bit for
//! bit where nothing was changed, the computed image elsewhere (soft mask edges as without it).
use adam_engine::{ConstantParams, Engine, NodeKind, RotoShape};
use std::path::{Path, PathBuf};

const W: u32 = 1024;
const H: u32 = 512;

fn write(path: &str, format: &str, keep_source: bool) -> NodeKind {
    NodeKind::Write {
        path: path.to_string(),
        format: format.into(),
        display: adam_render::icc::SRGB_TEXTURE.into(),
        view: String::new(),
        extra: String::new(),
        proj_id: 0,
        cam_id: 2,
        follow_viewer: false,
        range: 2,
        exr_compression: String::new(),
        out_space: String::new(),
        custom_first: 0,
        custom_last: 0,
        skip_existing: false,
        keep_source,
    }
}

/// An opaque ramp over the whole range with fine gradients in the shadows (where a few levels
/// matter most), 16-bit samples (8-bit ones: `>> 8`).
fn ramp(w: u32, h: u32) -> Vec<u16> {
    let mut v = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let r = (x * 65535 / (w - 1)) as u16;
            let g = ((y * 61 + x * 7) % 4096) as u16;
            let b = (((x ^ y) * 37) % 65536) as u16;
            v.extend_from_slice(&[r, g, b, 65535]);
        }
    }
    v
}

fn save_png(path: &Path, w: u32, h: u32, samples: &[u16], depth16: bool) {
    let f = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    let mut enc = png::Encoder::new(f, w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(if depth16 { png::BitDepth::Sixteen } else { png::BitDepth::Eight });
    let mut wr = enc.write_header().unwrap();
    let bytes: Vec<u8> = if depth16 { samples.iter().flat_map(|s| s.to_be_bytes()).collect() } else { samples.iter().map(|&s| (s >> 8) as u8).collect() };
    wr.write_image_data(&bytes).unwrap();
}

/// A 16-bit RGB TIFF with a straight alpha, as the Write's own TIFF is.
fn save_tiff16(path: &Path, w: u32, h: u32, samples: &[u16]) {
    let mut f = std::fs::File::create(path).unwrap();
    let mut enc = tiff::encoder::TiffEncoder::new(&mut f).unwrap();
    let mut image = enc.new_image::<tiff::encoder::colortype::RGB16>(w, h).unwrap();
    image.extra_samples(&[tiff::tags::ExtraSamples::UnassociatedAlpha]).unwrap();
    image.write_data(samples).unwrap();
}

/// The samples of a PNG as stored (8-bit ones as they are), by the `png` crate alone.
fn load_png(path: &Path) -> (u32, u32, Vec<u16>) {
    let mut dec = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(path).unwrap()));
    dec.set_transformations(png::Transformations::IDENTITY);
    let mut r = dec.read_info().unwrap();
    let mut buf = vec![0u8; r.output_buffer_size().unwrap()];
    let info = r.next_frame(&mut buf).unwrap();
    assert_eq!(info.color_type, png::ColorType::Rgba);
    let data = match info.bit_depth {
        png::BitDepth::Sixteen => buf[..info.buffer_size()].as_chunks::<2>().0.iter().map(|b| u16::from_be_bytes(*b)).collect(),
        _ => buf[..info.buffer_size()].iter().map(|&b| b as u16).collect(),
    };
    (info.width, info.height, data)
}

fn load_tiff(path: &Path) -> Vec<u16> {
    let mut dec = tiff::decoder::Decoder::new(std::io::BufReader::new(std::fs::File::open(path).unwrap())).unwrap();
    match dec.read_image().unwrap() {
        tiff::decoder::DecodingResult::U16(v) => v,
        _ => panic!("not 16-bit"),
    }
}

struct Scene {
    e: Engine,
    dir: PathBuf,
    read: usize,
    merge: usize,
    roto: usize,
}

/// Read → Merge (a red constant over the plate inside a soft rectangle, top right) and the
/// rectangle's mask (a Roto over a transparent constant).
fn scene(name: &str, plate_file: &str, make: impl FnOnce(&Path)) -> Option<Scene> {
    let (mut e, _, _) = adam_render::headless_engine(512).ok()?;
    let dir = std::env::temp_dir().join(format!("adam_keep_source_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let plate = dir.join(plate_file);
    make(&plate);
    let read = e.graph.add("Read", NodeKind::read(0, plate.to_string_lossy().replace('\\', "/")), vec![], [0.0, 0.0]);
    e.resolve_reads();
    let clear = e.graph.add("Clear", NodeKind::Constant(Box::new(ConstantParams { color: [0.0; 4], width: W, height: H })), vec![], [200.0, 0.0]);
    let mut rect = RotoShape::rectangle([640.0, 300.0], [960.0, 470.0]);
    rect.feather = 12.0;
    let roto = e.graph.add("Roto", NodeKind::Roto { shapes: vec![rect], invert: false }, vec![Some(clear), None], [200.0, 100.0]);
    let red = e.graph.add("Red", NodeKind::Constant(Box::new(ConstantParams { color: [0.8, 0.1, 0.05, 1.0], width: W, height: H })), vec![], [400.0, 0.0]);
    let merge = e.graph.add("Merge", NodeKind::Merge, vec![Some(red), Some(read), Some(roto)], [0.0, 200.0]);
    Some(Scene { e, dir, read, merge, roto })
}

impl Scene {
    fn path(&self, name: &str) -> String {
        format!("{}/{name}", self.dir.to_string_lossy().replace('\\', "/"))
    }

    /// The mask as the engine computes it (its alpha, read back from a float EXR).
    fn mask(&mut self) -> Vec<f32> {
        let out = self.path("mask");
        let mut kind = write(&out, "exr32", false);
        if let NodeKind::Write { display, .. } = &mut kind {
            display.clear();
        }
        let w = self.e.graph.add("Write mask", kind, vec![Some(self.roto)], [200.0, 300.0]);
        adam_render::render_write(&mut self.e, w, None, 1).unwrap();
        let (planes, _) = adam_exr::read_part_channels(Path::new(&format!("{out}.exr")), 0, &["A"]).unwrap();
        planes[0].data.clone()
    }

    fn render(&mut self, name: &str, format: &str, keep: bool) -> anyhow::Result<PathBuf> {
        let out = self.path(name);
        let inputs = if keep { vec![Some(self.merge), Some(self.read), Some(self.roto)] } else { vec![Some(self.merge)] };
        let w = self.e.graph.add(name, write(&out, format, keep), inputs, [0.0, 400.0]);
        let st = adam_render::render_write(&mut self.e, w, None, 1)?;
        Ok(st.path)
    }
}

#[test]
fn the_source_is_kept_bit_for_bit_where_the_mask_is_0() {
    let src = ramp(W, H);
    let Some(mut s) = scene("png16", "plate.png", |p| save_png(p, W, H, &src, true)) else { return };
    let mask = s.mask();
    assert_eq!(mask.len(), (W * H) as usize);
    let kept = load_png(&s.render("kept", "png16", true).unwrap());
    let off = load_png(&s.render("off", "png16", false).unwrap());
    assert_eq!((kept.0, kept.1), (W, H));
    let (kept, off) = (kept.2, off.2);
    let (mut zero, mut soft, mut full, mut drift, mut changed) = (0, 0, 0, 0, 0);
    for (i, &m) in mask.iter().enumerate() {
        let px = i * 4..i * 4 + 4;
        if m == 0.0 {
            zero += 1;
            assert_eq!(kept[px.clone()], src[px.clone()], "pixel {} {}: the source's samples where the mask is 0", i as u32 % W, i as u32 / W);
            drift += (off[px.clone()] != src[px]) as usize;
        } else {
            // the computed image, as the Write gives it without the option
            assert_eq!(kept[px.clone()], off[px.clone()], "pixel {} {}: the computed image where the mask is {m}", i as u32 % W, i as u32 / W);
            changed += (kept[px] != src[i * 4..i * 4 + 4]) as usize;
            if m < 1.0 {
                soft += 1;
            } else {
                full += 1;
            }
        }
    }
    assert!(zero > 0 && soft > 0 && full > 0, "a mask with an outside, soft edges and an inside: {zero} {soft} {full}");
    assert!(changed > full / 2, "the rectangle is changed ({changed} pixels)");
    // what the option is for: without it the untouched pixels drift (half float in the engine)
    assert!(drift > 0, "the plain round trip already was exact: the test shows nothing");
    std::fs::remove_dir_all(&s.dir).ok();
}

/// A mask smaller than the image (a matte at another format): 0 outside its own format, as any
/// mask reads it, so the source is kept there (the render was refused: "the mask gives no image").
#[test]
fn a_mask_smaller_than_the_image_keeps_the_source_outside_it() {
    let src = ramp(W, H);
    let Some(mut s) = scene("small_mask", "plate.png", |p| save_png(p, W, H, &src, true)) else { return };
    let small = s.e.graph.add("Small", NodeKind::Constant(Box::new(ConstantParams { color: [1.0; 4], width: 300, height: 200 })), vec![], [600.0, 0.0]);
    let out = s.path("small");
    let w = s.e.graph.add("small", write(&out, "png16", true), vec![Some(s.merge), Some(s.read), Some(small)], [0.0, 400.0]);
    let st = adam_render::render_write(&mut s.e, w, None, 1).expect("a smaller mask is a mask");
    let (_, _, kept) = load_png(&st.path);
    let same = (0..(W * H) as usize).filter(|i| kept[i * 4..i * 4 + 4] == src[i * 4..i * 4 + 4]).count();
    // every pixel outside the mask's tiles is the source's (inside its last tiles, past its
    // 300 x 200, the mask reads what its node leaves there, as for any node using it: the
    // computed image, never the source on a guess)
    let t = adam_core::TILE;
    let tiles_area = 300u32.div_ceil(t) * t * 200u32.div_ceil(t) * t;
    assert!(same >= (W * H - tiles_area) as usize, "{same} of {} pixels kept", W * H);
    std::fs::remove_dir_all(&s.dir).ok();
}

#[test]
fn an_8_bit_png_and_a_16_bit_tiff_keep_their_source_too() {
    let src = ramp(W, H);
    let src8: Vec<u16> = src.iter().map(|&v| v >> 8).collect();
    let Some(mut s) = scene("png8", "plate.png", |p| save_png(p, W, H, &src, false)) else { return };
    let mask = s.mask();
    let kept = load_png(&s.render("kept8", "png8", true).unwrap()).2;
    let off = load_png(&s.render("off8", "png8", false).unwrap()).2;
    for (i, &m) in mask.iter().enumerate() {
        let px = i * 4..i * 4 + 4;
        assert_eq!(&kept[px.clone()], if m == 0.0 { &src8[px.clone()] } else { &off[px.clone()] }, "8-bit pixel {i}, mask {m}");
    }
    std::fs::remove_dir_all(&s.dir).ok();

    let Some(mut s) = scene("tiff16", "plate.tif", |p| save_tiff16(p, W, H, &src)) else { return };
    let mask = s.mask();
    let kept = load_tiff(&s.render("kept16", "tiff16", true).unwrap());
    let off = load_tiff(&s.render("off16", "tiff16", false).unwrap());
    for (i, &m) in mask.iter().enumerate() {
        let px = i * 4..i * 4 + 4;
        assert_eq!(&kept[px.clone()], if m == 0.0 { &src[px.clone()] } else { &off[px.clone()] }, "TIFF pixel {i}, mask {m}");
    }
    std::fs::remove_dir_all(&s.dir).ok();
}

#[test]
fn what_cannot_be_kept_is_refused_saying_why() {
    let src = ramp(W, H);
    let Some(mut s) = scene("refused", "plate.png", |p| save_png(p, W, H, &src, true)) else { return };
    let err = |r: anyhow::Result<PathBuf>| r.expect_err("refused").to_string();
    // a format of another depth
    let e = err(s.render("depth", "png8", true));
    assert!(e.contains("16-bit") && e.contains("8-bit"), "{e}");
    // a float output
    let e = err(s.render("float", "exr16", true));
    assert!(e.contains("integer outputs only"), "{e}");
    // a source of another size
    let small = s.dir.join("small.png");
    save_png(&small, 512, 512, &ramp(512, 512), true);
    let r2 = s.e.graph.add("Small", NodeKind::read(0, small.to_string_lossy().replace('\\', "/")), vec![], [600.0, 0.0]);
    s.e.resolve_reads();
    let out = s.path("size");
    let w = s.e.graph.add("size", write(&out, "png16", true), vec![Some(s.merge), Some(r2), Some(s.roto)], [600.0, 400.0]);
    let e = adam_render::render_write(&mut s.e, w, None, 1).unwrap_err().to_string();
    assert!(e.contains("512 x 512") && e.contains("1024 x 512"), "{e}");
    // a source that is not a Read's file
    let w = s.e.graph.add("not a read", write(&s.path("nr"), "png16", true), vec![Some(s.merge), Some(s.merge), Some(s.roto)], [800.0, 400.0]);
    let e = adam_render::render_write(&mut s.e, w, None, 1).unwrap_err().to_string();
    assert!(e.contains("must be a Read"), "{e}");
    // the mask not connected
    let w = s.e.graph.add("no mask", write(&s.path("nm"), "png16", true), vec![Some(s.merge), Some(s.read), None], [1000.0, 400.0]);
    let e = adam_render::render_write(&mut s.e, w, None, 1).unwrap_err().to_string();
    assert!(e.contains("mask input is not connected"), "{e}");
    // nothing was written for any of them
    for n in ["depth.png", "float.exr", "size.png", "nr.png", "nm.png"] {
        assert!(!s.dir.join(n).exists(), "{n} written");
    }
    std::fs::remove_dir_all(&s.dir).ok();
}

/// The agent's tools (and `gear-comp --call`): the setting is set like any other, the Write gets
/// its two inputs, and the render keeps the source.
#[test]
fn the_agent_turns_it_on_and_wires_it() {
    use serde_json::json;
    let src = ramp(W, H);
    let Some(mut s) = scene("agent", "plate.png", |p| save_png(p, W, H, &src, true)) else { return };
    let cat: adam_engine::agent::Catalog = Vec::new();
    let call = |e: &mut Engine, name: &str, a: serde_json::Value| adam_engine::agent::call(e, &cat, name, &a);
    let out = s.path("agent");
    let w = s.e.graph.add("Write agent", write(&out, "png16", false), vec![Some(s.merge)], [0.0, 600.0]);
    assert_eq!(s.e.graph.get(w).unwrap().inputs.len(), 1);
    // left out of the node's value at its default, set all the same
    call(&mut s.e, "set_params", json!({"id": w, "changes": [{"path": "/kind/Write/keep_source", "value": true}]})).unwrap();
    assert_eq!(s.e.graph.get(w).unwrap().kind.input_names(), &["", "source", "mask"]);
    assert_eq!(s.e.graph.get(w).unwrap().inputs.len(), 3);
    // a setting the Write does not have is still refused
    let err = call(&mut s.e, "set_params", json!({"id": w, "changes": [{"path": "/kind/Write/keep_sauce", "value": true}]})).unwrap_err();
    assert!(err.contains("path not found"), "{err}");
    // even with a value that looks like a default, which the node's value would leave out
    let err = call(&mut s.e, "set_params", json!({"id": w, "changes": [{"path": "/kind/Write/skip_exisitng", "value": false}]})).unwrap_err();
    assert!(err.contains("path not found"), "{err}");
    let grade = s.e.graph.add("Grade", NodeKind::GradeClassic(Box::default()), vec![Some(s.read)], [600.0, 600.0]);
    let err = call(&mut s.e, "set_params", json!({"id": grade, "changes": [{"path": "/kind/GradeClassic/gian", "value": 0}]})).unwrap_err();
    assert!(err.contains("path not found"), "{err}");
    // a setting of another type, or a key inside a setting: never added
    for path in ["/kind/GradeClassic/keep_source", "/kind/Write/keep_source/0", "/kind/Write/path/extra"] {
        let id = if path.contains("GradeClassic") { grade } else { w };
        let err = call(&mut s.e, "set_params", json!({"id": id, "changes": [{"path": path, "value": 0}]})).unwrap_err();
        assert!(err.contains("path not found"), "{path}: {err}");
    }
    // a real field at its default is set (nothing to change)
    call(&mut s.e, "set_params", json!({"id": w, "changes": [{"path": "/kind/Write/skip_existing", "value": false}]})).unwrap();
    call(&mut s.e, "connect", json!({"from": s.read, "to": w, "input": 1})).unwrap();
    call(&mut s.e, "connect", json!({"from": s.roto, "to": w, "input": 2})).unwrap();
    let mask = s.mask();
    adam_render::render_write(&mut s.e, w, None, 1).unwrap();
    let kept = load_png(Path::new(&format!("{out}.png"))).2;
    for (i, &m) in mask.iter().enumerate().filter(|(_, &m)| m == 0.0) {
        assert_eq!(kept[i * 4..i * 4 + 4], src[i * 4..i * 4 + 4], "pixel {i}, mask {m}");
    }
    // turned off: the two inputs go, the file is as before the option
    call(&mut s.e, "set_params", json!({"id": w, "changes": [{"path": "/kind/Write/keep_source", "value": false}]})).unwrap();
    assert_eq!(s.e.graph.get(w).unwrap().inputs, vec![Some(s.merge)]);
    std::fs::remove_dir_all(&s.dir).ok();
}

/// The image and the mask are prepared together for the export: what one keeps until the end
/// (a Glow's blurred octaves, a Digital Film's whole input) is not dropped by preparing the
/// other, and a render with such nodes on both sides keeps its source.
#[test]
fn the_image_and_the_mask_keep_their_prepared_tiles_together() {
    let src = ramp(W, H);
    let Some(mut s) = scene("pins", "plate.png", |p| save_png(p, W, H, &src, true)) else { return };
    let glow = s.e.graph.add("Glow", NodeKind::Glow(Box::default()), vec![Some(s.merge)], [0.0, 300.0]);
    let film = s.e.graph.add("Film", NodeKind::DigitalFilm(Box::default()), vec![Some(s.roto)], [200.0, 300.0]);
    s.e.exact = true;
    s.e.prepare_exact(glow).unwrap();
    let image = s.e.pinned_keys();
    s.e.prepare_exact(film).unwrap();
    let mask = s.e.pinned_keys();
    assert!(!image.is_empty() && !mask.is_empty(), "both sides keep tiles: {} {}", image.len(), mask.len());
    // (prepared one after the other, the image's were dropped: what this test guards against)
    assert!(image.iter().any(|k| !mask.contains(k)), "the test shows nothing");
    s.e.prepare_exact_roots(&[glow, film]).unwrap();
    let both = s.e.pinned_keys();
    for k in image.iter().chain(&mask) {
        assert!(both.contains(k), "a prepared tile of one side dropped by the other");
    }
    s.e.unpin_all();
    s.e.exact = false;
    // the render itself, the mask through the film's whole-image pass: the source still kept
    // where that mask is 0
    let out = s.path("pins");
    let w = s.e.graph.add("Write pins", write(&out, "png16", true), vec![Some(glow), Some(s.read), Some(film)], [0.0, 500.0]);
    adam_render::render_write(&mut s.e, w, None, 1).unwrap();
    let mw = s.e.graph.add("Write film mask", {
        let mut k = write(&s.path("film_mask"), "exr32", false);
        if let NodeKind::Write { display, .. } = &mut k {
            display.clear();
        }
        k
    }, vec![Some(film)], [200.0, 500.0]);
    adam_render::render_write(&mut s.e, mw, None, 1).unwrap();
    let (planes, _) = adam_exr::read_part_channels(Path::new(&format!("{}.exr", s.path("film_mask"))), 0, &["A"]).unwrap();
    let kept = load_png(Path::new(&format!("{out}.png"))).2;
    let mut zero = 0;
    for (i, &m) in planes[0].data.iter().enumerate().filter(|(_, &m)| m == 0.0) {
        zero += 1;
        assert_eq!(kept[i * 4..i * 4 + 4], src[i * 4..i * 4 + 4], "pixel {i}, mask {m}");
    }
    assert!(zero > 0, "the film's mask is 0 somewhere");
    std::fs::remove_dir_all(&s.dir).ok();
}
