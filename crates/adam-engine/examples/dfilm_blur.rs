//! Gear Comp's Gaussian blur (the OpenCV way) on a float32 plane read from a file: w h sigma input output.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (w, h): (usize, usize) = (a[1].parse().unwrap(), a[2].parse().unwrap());
    let s: f64 = a[3].parse().unwrap();
    let b = std::fs::read(&a[4]).unwrap();
    let v: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let o = adam_engine::dfilm::grain::cv_gaussian_blur(&v, w, h, s, adam_engine::dfilm::grain::Border::Reflect);
    std::fs::write(&a[5], o.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
}
