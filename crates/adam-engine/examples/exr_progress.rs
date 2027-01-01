//! Decodes some layers of an EXR and prints the progress `load_layers_with` reports (no GPU).
//! cargo run --release -p adam-engine --example exr_progress -- <file.exr> [n layers]
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let path = std::path::PathBuf::from(args.next().expect("an EXR"));
    let n: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(10);
    let t0 = Instant::now();
    let src = adam_engine::Source::open_exr(&path, None)?;
    println!("header {:.2} s, {} layers", t0.elapsed().as_secs_f32(), src.layers.len());
    let idxs: Vec<usize> = (0..src.layers.len().min(n)).collect();
    let last = std::sync::Mutex::new(-1.0f32);
    src.load_layers_with(&idxs, &|f| {
        let mut l = last.lock().unwrap();
        if f - *l >= 0.1 || f >= 1.0 {
            *l = f;
            println!("{:6.2} s  {:5.1} %", t0.elapsed().as_secs_f32(), f * 100.0);
        }
    });
    println!("done {:.2} s", t0.elapsed().as_secs_f32());
    Ok(())
}
