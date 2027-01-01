//! A FrameRange set to black outside its range, rendered at a frame outside it (engine with a
//! graphics card; skipped without one): the frame is written black, in the input's format.

use adam_engine::{FrameRangeParams, NodeKind};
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

/// Frames 1..4 of a sequence through a FrameRange 2..3 with black outside, to a Write: frames 1 and
/// 4 stopped the render with "not enough video memory even alone" (the FrameRange gives no tile
/// there, which a render takes for a lack of memory), though the viewer showed them black.
#[test]
fn frame_range_black_outside_renders_black() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = std::env::temp_dir().join(format!("adam_frame_range_black_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for f in 1..=4 {
        png(&dir.join(format!("in.{f:04}.png")), f as u8 * 50);
    }
    let d = dir.to_string_lossy().replace('\\', "/");
    let rd = e.graph.add("Read1", NodeKind::read(0, format!("{d}/in.####.png")), vec![], [0.0, 0.0]);
    let fp = FrameRangeParams { first: 2, last: 3, black_outside: true };
    let fr = e.graph.add("FrameRange1", NodeKind::FrameRange(Box::new(fp)), vec![Some(rd)], [0.0, 100.0]);
    let w = e.graph.add("Write1", NodeKind::Write { path: format!("{d}/out.####.png"), format: "png8".into(), display: String::new(), view: String::new(), extra: String::new(), proj_id: 0, cam_id: 2, follow_viewer: false, range: 0, exr_compression: String::new(), out_space: String::new(), custom_first: 0, custom_last: 0, skip_existing: false, keep_source: false }, vec![Some(fr)], [0.0, 200.0]);
    e.resolve_reads();
    for f in 1..=4 {
        e.set_frame(f);
        e.graph.rehash(&e.sources);
        if let Err(err) = adam_render::render_write(&mut e, w, None, f) {
            panic!("frame {f}: {err}");
        }
        let img = image::open(dir.join(format!("out.{f:04}.png"))).unwrap().to_rgba8();
        assert_eq!(img.dimensions(), (4, 2), "frame {f}");
        let red = img.get_pixel(1, 1)[0];
        if f == 1 || f == 4 {
            assert!(img.pixels().all(|p| p[0] == 0 && p[1] == 0 && p[2] == 0), "frame {f}: black");
        } else {
            assert!(red > 0, "frame {f}: the input's frame {f}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
