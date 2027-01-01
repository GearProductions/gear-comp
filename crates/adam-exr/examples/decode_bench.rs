//! Decode benchmark: `cargo run --release --example decode_bench -- file.exr [n_parallel]`
use std::path::Path;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = Path::new(&args[1]);
    let par: usize = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(1);
    let info = adam_exr::info(path).unwrap();
    let part = &info.parts[0];
    let names: Vec<String> = part.channels.iter().map(|c| c.name.clone()).filter(|n| !n.starts_with("crypto")).take(66).collect();
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    println!("{} channels of {}", refs.len(), part.channels.len());
    let t = Instant::now();
    let d = std::fs::read(path).unwrap();
    println!("raw read of the file: {:.2} s ({} MB)", t.elapsed().as_secs_f64(), d.len() >> 20);
    for _ in 0..2 {
        let t = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..par {
                s.spawn(|| {
                    let (_, st) = adam_exr::read_part_channels(path, 0, &refs).unwrap();
                    st
                });
            }
        });
        println!("{par} decode(s) in parallel: {:.2} s", t.elapsed().as_secs_f64());
    }
}
