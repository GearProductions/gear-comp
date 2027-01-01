//! Gear Comp's grain fields for a film stock (compared with GearFilm): w h stock format output.
use adam_engine::dfilm::{film, grain};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (w, h): (usize, usize) = (a[1].parse().unwrap(), a[2].parse().unwrap());
    let st = film::stock(&a[3]).unwrap();
    let prof = grain::profile(Some(&st.grain), &st.category);
    let pitch = grain::pitch_um(w.max(h) as u32, &a[4], 36.0);
    let t = std::time::Instant::now();
    let n = grain::noise(w, h, &prof, pitch, 100.0, 1.0, st.monochrome(), 0).unwrap();
    eprintln!("{} plane(s) in {:.0} ms, sigma_d {}", n.planes.len(), t.elapsed().as_secs_f64() * 1e3, n.sigma_d);
    let mut bytes = Vec::new();
    for p in &n.planes {
        bytes.extend(p.iter().flat_map(|v| v.to_le_bytes()));
    }
    std::fs::write(&a[5], bytes).unwrap();
}
