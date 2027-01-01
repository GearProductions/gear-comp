//! Reloading a sequence Read: a re-rendered frame is detected then reloaded.
//! `cargo run --release -p adam-render --example reload_check -- C:/adam-test/reload`
use adam_engine::NodeKind;
use std::path::Path;

fn main() {
    let dir = std::env::args().nth(1).expect("folder");
    let (mut e, _, _) = adam_render::headless_engine(1000).unwrap();
    let (src, keep) = e.read_file(Path::new(&format!("{dir}/shot.0001.exr"))).unwrap();
    let id = e.graph.add("Read", NodeKind::read(src, keep.clone()), vec![], [0.0, 0.0]);
    println!("pattern {keep}, range {:?}", e.frame_range());
    e.set_frame(2);
    println!("before: changed on disk = {}", e.read_changed_on_disk(id));
    std::thread::sleep(std::time::Duration::from_millis(1100));
    // "new render" of frame 2: other content, other size
    std::fs::copy(format!("{dir}/shot.0003.exr"), format!("{dir}/shot.0002.exr")).unwrap();
    let f = std::fs::OpenOptions::new().write(true).open(format!("{dir}/shot.0002.exr")).unwrap();
    f.set_len(f.metadata().unwrap().len() + 7).unwrap();
    println!("after the render: changed on disk = {}", e.read_changed_on_disk(id));
    let n = e.reload_read(id);
    println!("Reload: {n} frame(s) reloaded; changed afterwards = {}", e.read_changed_on_disk(id));
    // a frame added at the end of the range
    std::fs::copy(format!("{dir}/shot.0003.exr"), format!("{dir}/shot.0004.exr")).unwrap();
    println!("frame 4 added: changed = {}, then Reload → range {:?}", e.read_changed_on_disk(id), { e.reload_read(id); e.frame_range() });
}
