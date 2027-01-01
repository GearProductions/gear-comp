//! play_check <video> [frames] [playback level 1..3]: simulates Gear Comp playback (timeline at 24 fps) on a clip:
//! at each step, the next frame is only taken if it is ready (read-ahead decoding), like
//! the UI playback loop. Reports the achieved rate and the total wait time.
use adam_engine::NodeKind;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let n: i32 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(48);
    let (mut e, _, _) = adam_render::headless_engine(4000)?;
    e.view_level = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(1);
    let (src, keep) = e.read_file(std::path::Path::new(&a[1]))?;
    e.graph.add("Read", NodeKind::read(src, keep), vec![], [0.0, 0.0]);
    e.graph.rehash(&e.sources);
    let range = e.frame_range().unwrap_or((1, 1));
    println!("range {range:?}");
    let t0 = std::time::Instant::now();
    let mut f = range.0;
    e.set_frame(f);
    let mut shown = 0;
    let (mut waits, mut first) = (0u32, None);
    while shown < n {
        if e.frame_is_ready(f) {
            if first.is_none() {
                first = Some(t0.elapsed());
            }
            shown += 1;
            f = if f >= range.1 { range.0 } else { f + 1 };
            e.set_frame(f);
        } else {
            waits += 1;
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }
    let total = t0.elapsed().as_secs_f64();
    let first = first.unwrap().as_secs_f64();
    println!("first frame ready in {:.2} s; {n} frames in {:.2} s → {:.1} fps (after the first: {:.1} fps)", first, total, n as f64 / total, (n - 1) as f64 / (total - first));
    let _ = waits;
    Ok(())
}
