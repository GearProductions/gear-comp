//! Physical Flare on the CPU: time of the ghosts alone, the bloom alone and both, at a viewer
//! size. `cargo run --release -p adam-engine --example flare_split [w h]`
use adam_engine::physical_flare::cpu::CpuPost;
use adam_engine::PhysicalFlareParams;
use glam::Vec4;

fn main() {
    let a: Vec<u32> = std::env::args().skip(1).filter_map(|s| s.parse().ok()).collect();
    let (w, h) = (a.first().copied().unwrap_or(1223), a.get(1).copied().unwrap_or(913));
    let mut img = vec![Vec4::new(0.02, 0.03, 0.02, 1.0); (w * h) as usize];
    for &(fx, fy, e) in &[(0.7f32, 0.15f32, 400.0f32), (0.45, 0.3, 200.0), (0.85, 0.55, 600.0), (0.2, 0.8, 80.0)] {
        img[((fy * h as f32) as u32 * w + (fx * w as f32) as u32) as usize] = Vec4::new(e, e, e, 1.0);
    }
    let counts = vec![Vec4::W; img.len()];
    for (name, fl, bl) in [("ghosts", true, false), ("bloom", false, true), ("both", true, true)] {
        let mut lp = PhysicalFlareParams::default();
        lp.flare.enabled = fl;
        lp.bloom.enabled = bl;
        let mut post = CpuPost::default();
        let cam = lp.camera();
        let t0 = std::time::Instant::now();
        let _ = post.run(&cam, [1.0; 3], [0.0; 2], &img, &counts, w, h, None);
        let first = t0.elapsed().as_secs_f64();
        let t1 = std::time::Instant::now();
        let _ = post.run(&cam, [1.0; 3], [0.0; 2], &img, &counts, w, h, None);
        println!("{name:<9} {w}x{h}: 1st computation {:.2} s, next {:.2} s", first, t1.elapsed().as_secs_f64());
    }
}
