//! Mixed draws (integers, uniforms, double / float normals) compared with numpy.
use adam_engine::nprand::Pcg64;
fn main() {
    let mut r = Pcg64::default_rng(101);
    let mut out: Vec<String> = Vec::new();
    for k in 0..2000 {
        match k % 6 {
            0 => out.push(format!("{}", r.integers(0, 4))),
            1 => out.push(format!("{:.17e}", r.uniform(0.18, 0.4))),
            2 => out.push(format!("{}", r.integers(2, 5))),
            3 => out.push(format!("{:.17e}", r.standard_normal())),
            4 => out.push(format!("{}", r.integers(0, 1 << 30))),
            _ => out.push(format!("{:.9e}", r.standard_normal_f32())),
        }
    }
    let mut big = vec![0f64; 200_000];
    for v in &mut big {
        *v = r.standard_normal();
    }
    out.push(format!("{:.17e}", big.iter().sum::<f64>()));
    out.push(format!("{:.17e}", r.normal(0.0, 0.5)));
    println!("{}", out.join("\n"));
}
