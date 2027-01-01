//! gear-comp-exrinfo <file.exr> [--read]
//! Prints parts and channels, then (with --read) measures reading of the
//! beauty part only (R, G, B, A).

use std::path::PathBuf;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let path = PathBuf::from(args.get(1).expect("usage: gear-comp-exrinfo <file.exr> [--read]"));
    let do_read = args.iter().any(|a| a == "--read");

    let t0 = Instant::now();
    let info = adam_exr::info(&path)?;
    let header_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let size = std::fs::metadata(&path)?.len();
    println!("{}  ({:.2} GB)  headers read in {:.1} ms", path.display(), size as f64 / 1e9, header_ms);
    println!("{} part(s)", info.parts.len());
    let mut total_channels = 0;
    for p in &info.parts {
        total_channels += p.channels.len();
        let chans: Vec<String> = p
            .channels
            .iter()
            .map(|c| format!("{}:{}", c.name, match c.sample_type {
                adam_core::SampleType::Half => "h",
                adam_core::SampleType::Float => "f",
                adam_core::SampleType::UInt => "u",
            }))
            .collect();
        println!(
            "  [{:2}] {:<22} data {} display {} {} {} chunks={}{}  {}",
            p.index,
            p.name.as_deref().unwrap_or("-"),
            p.data_window,
            p.display_window,
            p.compression,
            p.blocks,
            p.chunk_count,
            if p.deep { " DEEP" } else { "" },
            chans.join(" ")
        );
    }
    println!("{} channels in total", total_channels);

    if do_read {
        let part = adam_exr::find_beauty_part(&info).expect("no beauty part (R,G,B)");
        let has_a = info.parts[part].channels.iter().any(|c| c.name == "A");
        let chans: Vec<&str> = if has_a { vec!["R", "G", "B", "A"] } else { vec!["R", "G", "B"] };
        println!("\nReading part {} ({:?}) ...", part, chans);
        let (planes, st) = adam_exr::read_part_channels(&path, part, &chans)?;
        let px = planes[0].width() * planes[0].height();
        let mut sum = 0.0f64;
        let mut max = f32::MIN;
        for v in &planes[0].data {
            sum += *v as f64;
            max = max.max(*v);
        }
        println!(
            "  {} chunks, {:.1} MB decoded in {:.2} s  ({:.0} MB/s decoded, {:.1} Mpx/s)",
            st.chunks,
            st.decoded_bytes as f64 / 1e6,
            st.seconds,
            st.decoded_bytes as f64 / 1e6 / st.seconds,
            px as f64 / 1e6 / st.seconds
        );
        println!("  R: mean {:.4}, max {:.3}", sum / px as f64, max);
    }
    Ok(())
}
