//! Physical Flare on the CPU only, preview against final, on a synthetic image with a few
//! lights: timing and the bloom's lowest value (no black holes: >= 0).
//! `cargo run --release -p adam-engine --example flare_quality [w h]`
use adam_engine::physical_flare::cpu::CpuPost;
use adam_engine::{PhysicalFlareParams, PhysicalFlareQuality};
use glam::Vec4;

fn main() {
    let a: Vec<u32> = std::env::args().skip(1).filter_map(|s| s.parse().ok()).collect();
    let (w, h) = (a.first().copied().unwrap_or(9780), a.get(1).copied().unwrap_or(7300));
    let mut img = vec![Vec4::new(0.02, 0.03, 0.02, 1.0); (w * h) as usize];
    for &(fx, fy, r, e) in &[(0.7f32, 0.15f32, 6i32, 400.0f32), (0.45, 0.3, 4, 200.0), (0.85, 0.55, 10, 600.0), (0.2, 0.8, 3, 80.0)] {
        let (cx, cy) = ((fx * w as f32) as i32, (fy * h as f32) as i32);
        for y in -r..=r {
            for x in -r..=r {
                if x * x + y * y <= r * r {
                    img[((cy + y) as u32 * w + (cx + x) as u32) as usize] = Vec4::new(e, e * 0.95, e * 0.85, 1.0);
                }
            }
        }
    }
    let counts = vec![Vec4::W; img.len()];
    for q in [PhysicalFlareQuality::Preview, PhysicalFlareQuality::Final] {
        let mut lp = PhysicalFlareParams { quality: q, ..Default::default() };
        lp.bloom.enabled = true;
        let mut post = CpuPost::default();
        post.max_fft = q.max_fft();
        let t0 = std::time::Instant::now();
        let res = post.run(&lp.camera(), [1.0; 3], [0.0; 2], &img, &counts, w, h, None);
        let min = res.image.iter().map(|c| c[0].min(c[1]).min(c[2])).fold(f32::MAX, f32::min);
        println!("{q:?} {w}x{h}: {:.1} s, smallest value of the image {min:.4}", t0.elapsed().as_secs_f64());
    }
}
