//! Low-resolution field of a light leak (compared with GearFilm).
fn main() {
    let f = adam_engine::dfilm::effects::light_leak(8000, 8000, "left", "warm", 3);
    println!("{} {}", f.w, f.h);
    std::fs::write("C:/adam-test/dfilm/leak_low.f32", bytemuck::cast_slice(&f.data)).unwrap();
    let mut rng = adam_engine::nprand::Pcg64::default_rng(42);
    let n = adam_engine::dfilm::effects::smooth_noise_field(384, 384, 40.0, &mut rng);
    std::fs::write("C:/adam-test/dfilm/sn_field.f32", bytemuck::cast_slice(&n.data)).unwrap();
    let r = n.resample(384, 384);
    std::fs::write("C:/adam-test/dfilm/sn_full.f32", bytemuck::cast_slice(&r.data)).unwrap();
}
