//! Preparation time of Digital Film's display tables (default OCIO view).
fn main() -> anyhow::Result<()> {
    let cfg = adam_ocio::find_config(None).expect("OCIO config");
    let (d, v) = adam_ocio::default_display_view(&cfg).expect("view");
    for k in 0..2 {
        let t0 = std::time::Instant::now();
        let l = if std::env::var_os("CACHED").is_some() { adam_engine::dfilm::display::build_cached(&cfg, &d, &v)? } else { adam_engine::dfilm::display::build(&cfg, &d, &v)? };
        // table fingerprint (compare RAYON_NUM_THREADS=1 and all cores: bit-identical)
        let h = l.fwd.iter().chain(&l.inv).fold(0xcbf2_9ce4_8422_2325u64, |h, x| (h ^ x.to_bits() as u64).wrapping_mul(0x100_0000_01b3));
        println!("display tables {d} / {v} (try {k}): {:.0} ms ({} + {} values, fingerprint {h:016x})", t0.elapsed().as_secs_f64() * 1000.0, l.fwd.len(), l.inv.len());
    }
    Ok(())
}
