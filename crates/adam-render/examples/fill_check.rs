//! fill_check <clip>: cache fill while paused (fill_all): the cache must grow beyond
//! the 32-frame window, then stop when filling is turned off.
use adam_engine::NodeKind;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let (mut e, _, _) = adam_render::headless_engine(4000)?;
    let (src, keep) = e.read_file(std::path::Path::new(&a[1]))?;
    e.graph.add("Read", NodeKind::read(src, keep), vec![], [0.0, 0.0]);
    e.graph.rehash(&e.sources);
    e.view_level = 1;
    let go = || format!("{:.2} GB", adam_engine::seq::ram_usage().0 as f64 / (1u64 << 30) as f64);
    e.set_frame(1);
    std::thread::sleep(std::time::Duration::from_secs(6));
    println!("window of 32 frames, 6 s: cache {}", go());
    e.fill_all = true;
    e.prefetch_videos(1);
    std::thread::sleep(std::time::Duration::from_secs(10));
    println!("filling while paused, 10 s: cache {}", go());
    e.fill_all = false;
    e.prefetch_videos(1);
    std::thread::sleep(std::time::Duration::from_secs(2));
    let c1 = adam_engine::seq::ram_usage().0;
    std::thread::sleep(std::time::Duration::from_secs(4));
    let c2 = adam_engine::seq::ram_usage().0;
    println!("filling off: cache {} then {} 4 s later", format!("{:.2}", c1 as f64 / (1u64 << 30) as f64), go());
    let _ = c2;
    Ok(())
}
