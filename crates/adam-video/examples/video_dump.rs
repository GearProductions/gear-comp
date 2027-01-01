//! video_dump <video> <frame> <out.bin>: decoded frame (rgba f32, top rows first) for
//! reference comparisons; prints the header and decode time.
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let path = std::path::Path::new(&a[1]);
    let info = adam_video::probe(path)?;
    println!("{info:?}");
    let t = std::time::Instant::now();
    let f = adam_video::read_frame(path, a[2].parse()?)?;
    println!("frame {}: {} x {} in {:.0} ms", a[2], f.width, f.height, t.elapsed().as_secs_f64() * 1000.0);
    let bytes: Vec<u8> = f.rgba.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&a[3], bytes)?;
    Ok(())
}
