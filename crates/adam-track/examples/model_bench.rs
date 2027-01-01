//! model_bench <model folder> [steps]: the model's step on the graphics card, back to back on a
//! still frame after the warm-up, as a tracking run gives it (four points): time of each step.
fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut m = adam_track::Model::load(std::path::Path::new(args.get(1).expect("model folder")))?;
    let n: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(20).max(4);
    let t0 = std::time::Instant::now();
    m.warm()?;
    let warm = t0.elapsed().as_secs_f64() * 1e3;
    let s = m.info.resolution;
    let frame: Vec<f32> = (0..s * s * 3).map(|i| ((i * 7919) % 255) as f32 / 127.5 - 1.0).collect();
    let pts: Vec<[f32; 2]> = (0..4).map(|i| [0.2 + 0.2 * i as f32, 0.5]).collect();
    let mut p = adam_track::Points::new(&m.info, &pts);
    let mut t = Vec::new();
    for _ in 0..n {
        let t0 = std::time::Instant::now();
        m.step(&mut p, &frame)?;
        t.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let mut steady = t[2..].to_vec();
    steady.sort_by(f64::total_cmp);
    println!("{} ({} px): warm-up {warm:.0} ms, first step {:.0} ms, then {:.1} ms a step (median)", m.dir.display(), s, t[0], steady[steady.len() / 2]);
    Ok(())
}
