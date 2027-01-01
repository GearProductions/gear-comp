//! keep_check <clip>: playback at ½, then switch to ¼ (like a proxy change): the cache
//! must keep only the new resolution instead of adding both.
use adam_engine::NodeKind;

fn play(e: &mut adam_engine::Engine, range: (i32, i32), n: i32) {
    let mut f = range.0;
    e.set_frame(f);
    let mut shown = 0;
    while shown < n {
        if e.frame_is_ready(f) {
            shown += 1;
            f = if f >= range.1 { range.0 } else { f + 1 };
            e.set_frame(f);
        } else {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }
    std::thread::sleep(std::time::Duration::from_secs(2));
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let (mut e, _, _) = adam_render::headless_engine(4000)?;
    let (src, keep) = e.read_file(std::path::Path::new(&a[1]))?;
    e.graph.add("Read", NodeKind::read(src, keep), vec![], [0.0, 0.0]);
    e.graph.rehash(&e.sources);
    let range = e.frame_range().unwrap_or((1, 1));
    let go = |b: u64| format!("{:.2} GB", b as f64 / (1u64 << 30) as f64);
    e.view_level = 1;
    play(&mut e, range, 48);
    println!("after playback at ½: cache {}", go(adam_engine::seq::ram_usage().0));
    let freed = e.keep_level(2);
    e.view_level = 2;
    println!("switch to ¼: {} freed, cache {}", go(freed), go(adam_engine::seq::ram_usage().0));
    play(&mut e, range, 48);
    println!("after playback at ¼: cache {}", go(adam_engine::seq::ram_usage().0));
    Ok(())
}
