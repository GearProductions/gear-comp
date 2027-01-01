//! Time of the grain noise steps (draw, blur) for a w × h image.
use adam_engine::dfilm::grain;
use adam_engine::nprand::Pcg64;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (w, h): (usize, usize) = (a[1].parse().unwrap(), a[2].parse().unwrap());
    let mut rng = Pcg64::default_rng(7);
    let mut n = vec![0f32; w * h];
    let t = std::time::Instant::now();
    rng.fill_standard_normal_f32(&mut n);
    println!("draw: {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    for s in [0.5, 1.0, 2.0, 4.0] {
        let t = std::time::Instant::now();
        let _ = grain::cv_gaussian_blur(&n, w, h, s, grain::Border::Reflect);
        println!("blur sigma {s}: {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    }
}
