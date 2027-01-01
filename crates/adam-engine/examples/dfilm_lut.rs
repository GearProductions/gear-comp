//! Writes the 3D table of a film stock (float32, [r][g][b][c]) to compare it with GearFilm.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let st = adam_engine::dfilm::film::stock(&a[1]).expect("unknown film stock");
    let push: f64 = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let t = std::time::Instant::now();
    let lut = adam_engine::dfilm::film::film_lut(st, [1.0, 1.0, 1.0], &[], 1.0, push);
    eprintln!("{}: table in {:.0} ms", st.name, t.elapsed().as_secs_f64() * 1e3);
    let bytes: Vec<u8> = lut.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&a[2], bytes).unwrap();
}
