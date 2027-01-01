//! High-quality subjects drawn by the edge model of this computer (adam_matte::birefnet) and put
//! into an Auto Cryptomatte file, without a window: to look at the result on real pictures.
//!   cargo run --release -p adam-matte --example aicrypto_birefnet -- <photo> <analysis.exr> <out.exr> <model.onnx> <subject>…

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    anyhow::ensure!(args.len() >= 5, "usage: aicrypto_birefnet <photo> <analysis.exr> <out.exr> <model.onnx> <subject>…");
    let img = image::open(&args[0])?.to_rgb32f();
    let (pw, ph) = (img.width() as usize, img.height() as usize);
    let (w, h, manifest, mut planes) = adam_exr::read_cryptomatte(std::path::Path::new(&args[1]), "crypto_ai")?;
    let disp: Vec<f32> = if (pw, ph) == (w, h) { img.into_raw() } else { adam_matte::image::resize(&img.into_raw(), 3, pw, ph, w, h) };
    let t0 = std::time::Instant::now();
    let mut edges = adam_matte::birefnet::Edges::load(std::path::Path::new(&args[3]))?;
    println!("model loaded in {:.1} s", t0.elapsed().as_secs_f32());
    let mut subjects = Vec::new();
    for s in &args[4..] {
        let ids = adam_matte::subjects::ids_of(&manifest, s);
        anyhow::ensure!(!ids.is_empty(), "{s}: not in the Cryptomatte ({:?})", adam_matte::subjects::top_level(&manifest));
        let analysis = adam_matte::subjects::coverage(&planes, &ids);
        let t = std::time::Instant::now();
        if let Some(m) = edges.subject(&disp, w, h, &analysis)? {
            println!("{s}: drawn in {:.1} s", t.elapsed().as_secs_f32());
            subjects.push((ids, m));
        }
    }
    let rest = manifest.iter().find(|(n, _)| n == adam_matte::crypto::BACKGROUND).map(|(_, i)| *i);
    let veiled = adam_matte::subjects::replace(&mut planes, w, h, &subjects, rest);
    for (s, ids) in args[4..].iter().zip(&veiled) {
        let names: Vec<&str> = ids.iter().filter_map(|id| manifest.iter().find(|(_, i)| i == id).map(|(n, _)| n.as_str())).collect();
        if !names.is_empty() {
            println!("{s} veils {names:?}: kept as analysed there");
        }
    }
    adam_exr::write_cryptomatte(std::path::Path::new(&args[2]), w, h, "crypto_ai", &manifest, planes, None)?;
    println!("{w}x{h}: {} subject(s) put in, {:.1} s in all", subjects.len(), t0.elapsed().as_secs_f32());
    Ok(())
}
