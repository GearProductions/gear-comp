//! The Auto Cryptomatte on one photo, as the node computes it: the objects found (name, share of
//! the frame), the time each step takes, and the Cryptomatte EXR at the photo's size.
//!
//! usage: aicrypto_photo <model dir> <photo.jpg> <out.exr> [threshold] [fr]
//! GEAR_COMP_AICRYPTO_HD=1: with the HD edges (adam_matte::hd); GEAR_COMP_AICRYPTO_PREVIEW=<file.png>: the
//! objects in false colours, each object's colour weighted by its coverage.

use adam_matte::crypto::{analyse, Model, Settings};
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        anyhow::bail!("usage: aicrypto_photo <model dir> <photo.jpg> <out.exr> [threshold] [fr]");
    }
    let mut settings = Settings::default();
    if let Some(t) = a.get(4).and_then(|t| t.parse().ok()) {
        settings.threshold = t;
    }
    settings.english = a.get(5).map(String::as_str) != Some("fr");
    let t0 = Instant::now();
    let img = image::open(&a[2])?.to_rgb8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    let disp: Vec<f32> = img.as_raw().iter().map(|&v| v as f32 / 255.0).collect();
    let t1 = Instant::now();
    let mut model = Model::load(std::path::Path::new(&a[1]))?;
    let t2 = Instant::now();
    let mut last = Instant::now();
    let mut times = Vec::new();
    let mut an = analyse(&mut model, &disp, w, h, &settings, &mut |_, _| {
        times.push(last.elapsed().as_secs_f32());
        last = Instant::now();
    })?;
    if std::env::var_os("GEAR_COMP_AICRYPTO_HD").is_some() {
        anyhow::ensure!(model.has_hd(), "this model has no HD edges");
        let t = Instant::now();
        adam_matte::hd::refine(&mut model, &disp, w, h, &mut an, &mut |d, n| {
            if d == n || d % 10 == 0 {
                println!("  HD {d}/{n} ({:.1} s)", t.elapsed().as_secs_f32());
            }
        })?;
        println!("HD edges: {:.1} s", t.elapsed().as_secs_f32());
    }
    let t3 = Instant::now();
    // a second frame, the model warm (a shot's frames after the first)
    if std::env::var_os("GEAR_COMP_AICRYPTO_AGAIN").is_some() {
        let t = Instant::now();
        analyse(&mut model, &disp, w, h, &settings, &mut |_, _| {})?;
        println!("again: {:.2} s", t.elapsed().as_secs_f32());
        let t = Instant::now();
        let small = adam_matte::image::resize(&disp, 3, w, h, adam_matte::crypto::SIDE, adam_matte::crypto::SIDE);
        let t_r = t.elapsed().as_secs_f32();
        drop(small);
        let t = Instant::now();
        let f = model.encode(&disp, w, h)?;
        let t_e = t.elapsed().as_secs_f32();
        let t = Instant::now();
        let four: Vec<String> = settings.prompts().into_iter().take(4).collect();
        model.detect(&f, &four, settings.threshold, &mut |_, _| {})?;
        println!("resize {t_r:.2} s, resize + encode {t_e:.2} s, four prompts {:.3} s", t.elapsed().as_secs_f32());
    }
    if let Some(png) = std::env::var_os("GEAR_COMP_AICRYPTO_PREVIEW") {
        let mut out = vec![0f32; an.w * an.h * 3];
        for (k, (_, m)) in an.mattes.iter().enumerate() {
            let hue = (k as f32 * 0.618) % 1.0;
            let c = [(hue * 6.0 - 3.0).abs() - 1.0, 2.0 - (hue * 6.0 - 2.0).abs(), 2.0 - (hue * 6.0 - 4.0).abs()].map(|v| 0.2 + 0.75 * v.clamp(0.0, 1.0));
            for (i, &v) in m.iter().enumerate() {
                for j in 0..3 {
                    out[i * 3 + j] += v * c[j];
                }
            }
        }
        let bytes: Vec<u8> = out.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0) as u8).collect();
        image::RgbImage::from_raw(an.w as u32, an.h as u32, bytes).expect("size").save(png)?;
    }
    let t3b = Instant::now();
    let (manifest, ranks) = an.ranks(w, h, adam_exr::crypto_id);
    // with the HD edges, the objects' own colours in their soft edges (the photo's sRGB made linear)
    let edges = std::env::var_os("GEAR_COMP_AICRYPTO_HD").is_some().then(|| {
        let t = Instant::now();
        let lin: Vec<f32> = disp.iter().map(|&v| if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }).collect();
        let e = adam_matte::unmix::edge_deltas(&lin, w, h, &ranks);
        println!("edge colours: {:.1} s", t.elapsed().as_secs_f32());
        e
    });
    adam_exr::write_cryptomatte(std::path::Path::new(&a[3]), w, h, "crypto_ai", &manifest, ranks, edges)?;
    let t4 = Instant::now();
    let mut by_area: Vec<(&String, f32)> = an.mattes.iter().map(|(n, m)| (n, m.iter().sum::<f32>() / m.len() as f32)).collect();
    by_area.sort_by(|x, y| y.1.total_cmp(&x.1));
    for (n, s) in &by_area {
        println!("  {n:28} {:.4}", s);
    }
    let first = times.first().copied().unwrap_or(0.0);
    let rest: f32 = times.iter().skip(1).sum::<f32>() / (times.len().max(2) - 1) as f32;
    println!(
        "{w}x{h}: {} entries; photo {:.1} s, model {:.1} s, encode + first prompt {first:.2} s, then {rest:.3} s per prompt ({} prompts), analysis {:.1} s, EXR {:.1} s",
        an.mattes.len(),
        (t1 - t0).as_secs_f32(),
        (t2 - t1).as_secs_f32(),
        times.len(),
        (t3 - t2).as_secs_f32(),
        (t4 - t3b).as_secs_f32()
    );
    Ok(())
}
