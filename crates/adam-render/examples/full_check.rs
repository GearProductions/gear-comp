//! full_check <clip> [frame]: paused at full resolution (100 % view), like the UI:
//! every "ready?" call must return immediately (never a blocking decode),
//! the full resolution being prepared in the background. Reports the longest call and the delay before "ready".
use adam_engine::NodeKind;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let (mut e, _, _) = adam_render::headless_engine(4000)?;
    e.view_level = 1;
    let (src, keep) = e.read_file(std::path::Path::new(&a[1]))?;
    e.graph.add("Read", NodeKind::read(src, keep), vec![], [0.0, 0.0]);
    e.graph.rehash(&e.sources);
    let f: i32 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(10);
    e.set_frame(f);
    let t0 = std::time::Instant::now();
    let mut worst = 0f64;
    loop {
        let t = std::time::Instant::now();
        let ok = e.frame_is_ready_at(f, 0);
        worst = worst.max(t.elapsed().as_secs_f64());
        if ok {
            break;
        }
        if t0.elapsed().as_secs() > 60 {
            println!("not ready in 60 s");
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    println!("full resolution ready in {:.2} s; longest “ready?” call: {:.1} ms", t0.elapsed().as_secs_f64(), worst * 1e3);
    Ok(())
}
