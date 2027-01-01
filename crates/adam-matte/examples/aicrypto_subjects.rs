//! High-quality subjects put into an Auto Cryptomatte file (as Gear Comp's Auto Cryptomatte node does
//! with the AI mask server's mattes), without a window: to look at the result on real pictures.
//!   cargo run --release -p adam-matte --example aicrypto_subjects -- <in.exr> <out.exr> <subject: person_1> <matte.exr> [<subject> <matte.exr>…]
//! A matte is an EXR whose A channel is the subject's matte (any size, resized to the Cryptomatte's).

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    anyhow::ensure!(
        args.len() >= 4 && args.len().is_multiple_of(2),
        "usage: aicrypto_subjects <in.exr> <out.exr> <subject> <matte.exr> [<subject> <matte.exr>…]"
    );
    let t0 = std::time::Instant::now();
    let (w, h, manifest, mut planes) = adam_exr::read_cryptomatte(std::path::Path::new(&args[0]), "crypto_ai")?;
    let mut subjects = Vec::new();
    for pair in args[2..].chunks(2) {
        let ids = adam_matte::subjects::ids_of(&manifest, &pair[0]);
        anyhow::ensure!(!ids.is_empty(), "{}: not in the Cryptomatte ({:?})", pair[0], adam_matte::subjects::top_level(&manifest));
        let (mut a, _) = adam_exr::read_part_channels(std::path::Path::new(&pair[1]), 0, &["A"])?;
        let a = a.pop().expect("one");
        subjects.push((ids, adam_matte::subjects::resize(&a.data, a.window.width(), a.window.height(), w, h)));
    }
    let t1 = t0.elapsed().as_secs_f32();
    let rest = manifest.iter().find(|(n, _)| n == adam_matte::crypto::BACKGROUND).map(|(_, i)| *i);
    let veiled = adam_matte::subjects::replace(&mut planes, w, h, &subjects, rest);
    for (pair, ids) in args[2..].chunks(2).zip(&veiled) {
        let names: Vec<&str> = ids.iter().filter_map(|id| manifest.iter().find(|(_, i)| i == id).map(|(n, _)| n.as_str())).collect();
        if !names.is_empty() {
            println!("{} veils {names:?}: kept as analysed there", pair[0]);
        }
    }
    let t2 = t0.elapsed().as_secs_f32();
    adam_exr::write_cryptomatte(std::path::Path::new(&args[1]), w, h, "crypto_ai", &manifest, planes, None)?;
    println!(
        "{w}x{h}: {} subject(s) put in — read {t1:.1} s, put in {:.1} s, written {:.1} s",
        subjects.len(),
        t2 - t1,
        t0.elapsed().as_secs_f32() - t2
    );
    Ok(())
}
