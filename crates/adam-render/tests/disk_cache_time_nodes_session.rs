//! A DiskCache below a FrameHold, in one session, when the plate frame the hold shows is rendered
//! again on disk. Until the Read is reloaded the session still shows the frame it opened, and the
//! cache must not file that old picture under the new file's key (a render in another session
//! then served it); once reloaded, the next precache computes the new picture under a new key. The
//! key of an image was remembered by the session's hash alone, which a Reload of a frame another
//! frame shows did not change, so the cache kept saying the frame was on disk. Engine with a
//! graphics card; skipped without one.

use adam_engine::{DiskCacheParams, FrameHoldParams, NodeKind};
use std::path::Path;

/// An EXR plate frame of 8 × 4 pixels of value `v`.
fn plate(path: &Path, v: f32) {
    exr::prelude::write_rgba_file(path, 8, 4, |_, _| (v, v, v, 1.0f32)).unwrap();
}

#[test]
fn a_held_plate_frame_rendered_again_is_cached_again_in_the_same_session() {
    let dir = std::env::temp_dir().join(format!("adam_dc_time_session_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // (this test binary's own folder: the user's is never touched)
    std::env::set_var("GEAR_COMP_NODE_CACHE", dir.join("nodes"));
    std::env::set_var("GEAR_COMP_NODE_CACHE_GB", "1");
    let Ok((mut e, _, _)) = adam_render::headless_engine(256) else { return };
    for f in 1001..=1006 {
        plate(&dir.join(format!("plate.{f}.exr")), (f - 1000) as f32 * 0.1);
    }
    let (src, path) = e.read_file_as(&dir.join("plate.1001.exr"), true).unwrap();
    let read = e.graph.add("Read1", NodeKind::read(src, path), vec![], [0.0, 0.0]);
    let hold = e.graph.add("Hold", NodeKind::FrameHold(Box::new(held())), vec![Some(read)], [0.0, 100.0]);
    let cache = e.graph.add("Cache", NodeKind::DiskCache(Box::new(DiskCacheParams::default())), vec![Some(hold)], [0.0, 200.0]);
    e.set_frame(1005);
    assert_eq!(e.node_cache_fill(cache), Ok(true), "computed and written");
    e.node_cache_flush();
    assert_eq!(e.node_cache_fill(cache), Ok(false), "already on disk");
    let red = |e: &mut adam_engine::Engine, n: usize| e.read_pixels(n, adam_engine::RGBA, 0, 0, 1, 1).2[0][0];
    let old = red(&mut e, hold);
    // plate frame 1003 rendered again (its time differs)
    plate(&dir.join("plate.1003.exr"), 2.0);
    let later = std::time::SystemTime::now() + std::time::Duration::from_secs(5);
    std::fs::File::options().write(true).open(dir.join("plate.1003.exr")).unwrap().set_modified(later).unwrap();
    // not reloaded: the session shows the frame it opened, and the cache has it
    assert_eq!(e.node_cache_fill(cache), Ok(false), "the frame as this session reads it is on disk");
    assert_eq!(red(&mut e, hold), old);
    // reloaded: the new picture, computed again under another key
    assert_eq!(e.reload_read(read), 1);
    assert_eq!(e.node_cache_fill(cache), Ok(true), "the held frame reloaded: another key, computed again");
    e.node_cache_flush();
    let new = red(&mut e, hold);
    assert!(new > old + 0.1, "{old} -> {new}");
    assert_eq!(red(&mut e, cache), new);
    // another session reads the new picture from the cache
    let (mut e2, _, _) = adam_render::headless_engine(256).unwrap();
    let (src, path) = e2.read_file_as(&dir.join("plate.1001.exr"), true).unwrap();
    let read2 = e2.graph.add("Read1", NodeKind::read(src, path), vec![], [0.0, 0.0]);
    let hold2 = e2.graph.add("Hold", NodeKind::FrameHold(Box::new(held())), vec![Some(read2)], [0.0, 100.0]);
    let cache2 = e2.graph.add("Cache", NodeKind::DiskCache(Box::new(DiskCacheParams::default())), vec![Some(hold2)], [0.0, 200.0]);
    e2.set_frame(1005);
    assert_eq!(e2.node_cache_fill(cache2), Ok(false), "the new picture is on disk");
    assert_eq!(red(&mut e2, cache2), new);
    let _ = std::fs::remove_dir_all(&dir);
}

fn held() -> FrameHoldParams {
    FrameHoldParams { frame: 1003.0, ..Default::default() }
}
