//! Parallel float32 normal draw == sequential draw, bit for bit (values and final state),
//! and the time saved. `cargo run --release -p adam-engine --example nprand_par`
use adam_engine::nprand::Pcg64;

fn main() {
    let mut bad = 0;
    for (seed, n, pre) in [(0u64, 1usize << 20, 0usize), (7, 3_000_001, 1), (7926, 5_123_457, 3), (42, 20_000_000, 2), (1, 75_000_000, 0)] {
        let mut a = Pcg64::default_rng(seed);
        let mut b = Pcg64::default_rng(seed);
        // any starting state (32-bit reserve full or empty)
        for _ in 0..pre {
            a.next_u32();
            b.next_u32();
        }
        let mut va = vec![0f32; n];
        let t = std::time::Instant::now();
        for v in va.iter_mut() {
            *v = a.standard_normal_f32();
        }
        let ts = t.elapsed().as_secs_f64();
        let mut vb = vec![0f32; n];
        let t = std::time::Instant::now();
        b.fill_standard_normal_f32(&mut vb);
        let tp = t.elapsed().as_secs_f64();
        let diff = va.iter().zip(&vb).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        let after = (0..1000).all(|_| a.standard_normal_f32().to_bits() == b.standard_normal_f32().to_bits()) && a.next_u64() == b.next_u64();
        println!("seed {seed}, {n} draws: {diff} differences, final state {} — sequential {:.0} ms, parallel {:.0} ms", if after { "identical" } else { "DIFFERENT" }, ts * 1e3, tp * 1e3);
        if diff > 0 || !after {
            bad += 1;
        }
    }
    println!("{}", if bad == 0 { "OK" } else { "FAILED" });
}
