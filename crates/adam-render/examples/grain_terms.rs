//! Terms of the grain computed by the GPU, per level (check without a GPU).
use adam_engine::dfilm::{film, grain, DigitalFilmParams};

fn main() {
    let dp = DigitalFilmParams::grain_node();
    let g = &dp.grain;
    let st = film::stock(&g.source);
    let prof = grain::profile(st.map(|s| &s.grain), st.map_or("bw", |s| s.category.as_str()));
    let pitch = grain::pitch_um(10000, &g.format, g.custom_mm);
    println!("{} format {} size {} intensity {}: {prof:?}, pitch {pitch:.3} µm", g.source, g.format, g.size, g.intensity);
    for level in 0..6 {
        match grain::gpu_grain(&prof, pitch, 100.0, g.size as f64, false, level) {
            None => println!("level {level}: none (old computation)"),
            Some((w, sd, _, _)) => {
                let f = |i: usize| f32::from_bits(w[i]);
                let terms: Vec<String> = (0..w.len() / 6).map(|t| format!("[f{} σ{:.2} r{} {:+.3} {:+.3} {:+.3}]", w[t * 6], f(t * 6 + 1), w[t * 6 + 2], f(t * 6 + 3), f(t * 6 + 4), f(t * 6 + 5))).collect();
                // expected standard deviation per channel (independent streams, terms of the same stream correlated: simple upper bound)
                println!("level {level}: σd {sd:.4}, {} terms {}", terms.len(), terms.join(" "));
            }
        }
    }
}
