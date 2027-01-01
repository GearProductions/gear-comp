//! Compares our draws with numpy's (float32 binary file written by numpy).
//! `cargo run --release -p adam-engine --example nprand_check -- seed file.bin`
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let seed: u64 = a[1].parse().unwrap();
    let bytes = std::fs::read(&a[2]).unwrap();
    let want: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut g = adam_engine::nprand::Pcg64::default_rng(seed);
    let mut got = vec![0f32; want.len()];
    let t = std::time::Instant::now();
    g.fill_standard_normal_f32(&mut got);
    let dt = t.elapsed();
    let diff = want.iter().zip(&got).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    let first = want.iter().zip(&got).position(|(a, b)| a.to_bits() != b.to_bits());
    println!("{} draws in {:.2} s: {} different (first: {:?})", want.len(), dt.as_secs_f64(), diff, first);
    println!("numpy start     {:?}", &want[..4]);
    println!("Gear Comp start {:?}", &got[..4]);
}
