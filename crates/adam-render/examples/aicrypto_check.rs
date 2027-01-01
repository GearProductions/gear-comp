//! An Auto Cryptomatte's file read back through the node graph: Read → Auto Cryptomatte →
//! Cryptomatte picking one name. The matte's share of the frame must be the analysis', the
//! picker must name what is under it, and `/name/*` must pick an object's parts.
//!
//! usage: aicrypto_check <photo> <its Cryptomatte EXR (aicrypto_photo)> <name> <expected share> [parent] [the photo at another size]

use adam_engine::{AiCryptoParams, Engine, NodeKind, RGBA};

fn share(e: &mut Engine, n: usize, w: u32, h: u32) -> f64 {
    e.graph.rehash(&e.sources);
    let px = e.read_pixels(n, RGBA, 0, 0, w as i32, h as i32).2;
    px.iter().map(|p| p[3] as f64).sum::<f64>() / px.len() as f64
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 5 {
        anyhow::bail!("usage: aicrypto_check <photo> <crypto exr> <name> <expected share> [parent]");
    }
    let (mut e, _, _) = adam_render::headless_engine(4000)?;
    // the node's folder: the file as frame 1
    let dir = std::env::temp_dir().join(format!("gc_aicrypto_{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    std::fs::copy(&a[2], dir.join("1.exr"))?;
    let src = e.source_for_path(std::path::Path::new(&a[1]))?;
    let (w, h) = (e.sources[src].width, e.sources[src].height);
    let rd = e.graph.add("Read", NodeKind::read(src, a[1].clone()), vec![], [0.0, 0.0]);
    let ap = AiCryptoParams { dir: dir.display().to_string(), frames: [1].into(), ..Default::default() };
    let ai = e.graph.add("Auto Cryptomatte", NodeKind::AiCryptomatte(Box::new(ap)), vec![Some(rd)], [0.0, 0.0]);
    let pick = |sel: &str| NodeKind::Cryptomatte {
        layer: "crypto_ai".into(),
        selection: vec![sel.into()],
        matte_only: false,
        preview: false,
        strokes: vec![],
        edge_colours: false,
    };
    let cm = e.graph.add("Cryptomatte", pick(&a[3]), vec![Some(ai)], [0.0, 0.0]);
    let mut fails = 0;
    for frame in [1, 7] {
        e.set_frame(frame);
        let got = share(&mut e, cm, w, h);
        let want: f64 = a[4].parse()?;
        let ok = (got - want).abs() < 0.01;
        fails += !ok as u32;
        println!("frame {frame}: {} covers {got:.4} of the frame (analysis {want:.4}) {}", a[3], if ok { "ok" } else { "FAILED" });
    }
    // the picker over the middle of the frame's top (y down) and its bottom
    for (x, y) in [(w / 2, h / 50), (w / 2, h - h / 50)] {
        println!("picker at {x}, {y}: {:?}", e.crypto_pick(cm, x, y));
    }
    // an object's parts by joker, against the sum of each
    if let Some(parent) = a.get(5) {
        if let Some(NodeKind::Cryptomatte { selection, .. }) = e.graph.get_mut(cm).map(|n| &mut n.kind) {
            *selection = vec![format!("{parent}/*")];
        }
        let all = share(&mut e, cm, w, h);
        let mut parts = 0.0;
        // every part name the analysis may give, in both languages
        let mut words: Vec<String> = adam_matte::crypto::Settings::default().parts.into_iter().flat_map(|(_, ps)| ps).collect();
        words.extend(["rest", "feuilles", "tronc", "tiges", "fenetres", "toit", "murs", "reste"].map(String::from));
        words.sort();
        words.dedup();
        for p in &words {
            if let Some(NodeKind::Cryptomatte { selection, .. }) = e.graph.get_mut(cm).map(|n| &mut n.kind) {
                *selection = vec![format!("{parent}/{p}")];
            }
            parts += share(&mut e, cm, w, h);
        }
        let ok = (all - parts).abs() < 0.002 && all > 0.0;
        fails += !ok as u32;
        println!("{parent}/*: {all:.4}, its parts one by one {parts:.4} {}", if ok { "ok" } else { "FAILED" });
    }
    // the Cryptomatte panel's list of layers: the node's own
    let layers: Vec<String> = e.crypto_manifests(cm).into_iter().map(|m| m.layer).collect();
    let ok = layers.iter().any(|l| l == "crypto_ai");
    fails += !ok as u32;
    println!("manifests seen by the Cryptomatte: {layers:?} {}", if ok { "ok" } else { "FAILED" });
    // not a still: a frame not analysed is black
    if let Some(NodeKind::AiCryptomatte(ap)) = e.graph.get_mut(ai).map(|n| &mut n.kind) {
        ap.still = false;
    }
    e.set_frame(7);
    if let Some(NodeKind::Cryptomatte { selection, .. }) = e.graph.get_mut(cm).map(|n| &mut n.kind) {
        *selection = vec![a[3].clone()];
    }
    let off = share(&mut e, cm, w, h);
    fails += (off > 0.0) as u32;
    println!("not a still, frame 7: {off:.4} {}", if off == 0.0 { "ok" } else { "FAILED" });
    e.set_frame(1);
    // the input at another size than the analysis': not used (black), no crash
    if let Some(small) = a.get(6) {
        let s2 = e.source_for_path(std::path::Path::new(small))?;
        let (w2, h2) = (e.sources[s2].width, e.sources[s2].height);
        if let Some(n) = e.graph.get_mut(rd) {
            n.kind = NodeKind::read(s2, small.clone());
        }
        let got = share(&mut e, cm, w2, h2);
        let stale = e.aicrypto_stale(ai);
        let ok = got == 0.0 && stale;
        fails += !ok as u32;
        println!("input of {w2}x{h2} against an analysis of {w}x{h}: {got:.4}, stale {stale} {}", if ok { "ok" } else { "FAILED" });
        if let Some(n) = e.graph.get_mut(rd) {
            n.kind = NodeKind::read(src, a[1].clone());
        }
    }
    // disabled: no Cryptomatte, nothing picked
    e.graph.get_mut(ai).unwrap().disabled = true;
    let off = share(&mut e, cm, w, h);
    fails += (off > 0.0) as u32;
    println!("node disabled: {off:.4} {}", if off == 0.0 { "ok" } else { "FAILED" });
    let _ = std::fs::remove_dir_all(&dir);
    if fails > 0 {
        anyhow::bail!("{fails} check(s) failed");
    }
    Ok(())
}
