//! A Retime's frame range follows its speed: the timeline and a Write's default range took its
//! input's own (a plate slowed to half speed rendered half its frames, one at double speed its
//! last frame held over the second half). Engine with a graphics card; skipped without one.

use adam_engine::{Curve, NodeKind, RetimeParams};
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

#[test]
fn retime_range_follows_its_speed() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    let dir = std::env::temp_dir().join(format!("adam_retime_range_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for f in 1001..=1010 {
        png(&dir.join(format!("plate.{f:04}.png")), (f - 1000) as u8 * 10);
    }
    let d = dir.to_string_lossy().replace('\\', "/");
    let read = e.graph.add("Read1", NodeKind::read(0, format!("{d}/plate.####.png")), vec![], [0.0, 0.0]);
    let rt = e.graph.add("Retime1", NodeKind::Retime(Box::new(RetimeParams { speed: 0.5, start: 1001, method: "nearest".into(), ..Default::default() })), vec![Some(read)], [0.0, 100.0]);
    e.resolve_reads();
    let set = |e: &mut adam_engine::Engine, f: &dyn Fn(&mut RetimeParams)| {
        if let Some(NodeKind::Retime(rp)) = e.graph.get_mut(rt).map(|n| &mut n.kind) {
            f(rp);
        }
    };
    assert_eq!(e.frame_range_of(read), Some((1001, 1010)));
    // half speed: twice the frames, the timeline's too (the Retime ends the tree)
    assert_eq!(e.frame_range_of(rt), Some((1001, 1019)));
    assert_eq!(e.frame_range(), Some((1001, 1019)));
    // double speed: half
    set(&mut e, &|rp| rp.speed = 2.0);
    assert_eq!(e.frame_range_of(rt), Some((1001, 1005)));
    // backwards about 1005
    set(&mut e, &|rp| (rp.speed, rp.start) = (-1.0, 1005));
    assert_eq!(e.frame_range_of(rt), Some((1000, 1009)));
    // a TimeOffset after it shifts the retimed range
    set(&mut e, &|rp| (rp.speed, rp.start) = (0.5, 1001));
    let to = e.graph.add("TimeOffset1", NodeKind::TimeOffset { offset: 10 }, vec![Some(rt)], [0.0, 200.0]);
    assert_eq!(e.frame_range_of(to), Some((1011, 1029)));
    // the input time following no frame (frame timing, a hold, a speed that is animated): the input's range
    set(&mut e, &|rp| rp.timing = "frame".into());
    assert_eq!(e.frame_range_of(rt), Some((1001, 1010)));
    set(&mut e, &|rp| (rp.timing, rp.speed) = ("speed".into(), 0.0));
    assert_eq!(e.frame_range_of(rt), Some((1001, 1010)));
    set(&mut e, &|rp| rp.speed = 0.5);
    let mut c = Curve::default();
    c.set_key(1001.0, 0.5);
    c.set_key(1010.0, 2.0);
    e.graph.get_mut(rt).unwrap().anim.insert("/kind/Retime/speed".into(), c);
    assert_eq!(e.frame_range_of(rt), Some((1001, 1010)));
    e.graph.get_mut(rt).unwrap().anim.clear();
    // disabled: its input passed on as it is
    e.graph.get_mut(rt).unwrap().disabled = true;
    assert_eq!(e.frame_range_of(rt), Some((1001, 1010)));
    e.graph.get_mut(rt).unwrap().disabled = false;
    // a Write after it renders the whole retimed shot
    let w = e.graph.add("Write1", NodeKind::Write { path: format!("{d}/out.####.png"), format: "png8".into(), display: String::new(), view: String::new(), extra: String::new(), proj_id: 0, cam_id: 2, follow_viewer: false, range: 0, exr_compression: String::new(), out_space: String::new(), custom_first: 0, custom_last: 0, skip_existing: false, keep_source: false }, vec![Some(rt)], [0.0, 300.0]);
    assert_eq!(adam_render::farm::write_range(&mut e, w), Some((1001, 1019)));
    let _ = std::fs::remove_dir_all(&dir);
}
