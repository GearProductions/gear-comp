//! Video tones in the viewer: a video read by a Read, then shown as the viewer shows it (OCIO
//! view, its baked LUT, or plain sRGB), against the file as a media player shows it.
//! `video_tone_check bars.mp4 9 [space code]`: a video of 9 grey bars (8-bit codes 16 … 255),
//! each bar's displayed value.
//! `video_tone_check clip.mp4 0 <space code> frame1.png`: the whole first frame against a
//! reference PNG (FFmpeg's, as a player shows it); space 0 = chosen as the interface does for a
//! viewer in the ACES view of an sRGB display.
use adam_engine::{NodeKind, RGBA};
use std::path::Path;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let bars: usize = a[2].parse()?;
    let over = a.get(3).and_then(|c| c.parse::<f32>().ok()).and_then(adam_engine::image_io::InputSpace::from_code);
    let (mut e, _, _) = adam_render::headless_engine(2000)?;
    let src = e.source_for_path_space(Path::new(&a[1]), over)?;
    let rd = e.graph.add("Read", NodeKind::read(src, a[1].clone()), vec![], [0.0, 0.0]);
    // space 0: chosen as the interface does for a viewer in the ACES view of an sRGB display
    if a.get(3).map(String::as_str) == Some("0") {
        e.viewer_ocio = Some(("sRGB - Display".into(), "ACES 2.0 - SDR 100 nits (Rec.709)".into()));
        e.settle_display_space(rd);
        println!("space chosen: {:?}", adam_engine::image_io::InputSpace::from_code(e.graph.get(rd).unwrap().params[0]).map(|s| s.label()));
    }
    if let Some(sp) = over {
        e.graph.get_mut(rd).unwrap().params[0] = sp.code();
        e.resolve_reads();
    }
    let (w, h) = e.graph.size(rd, &e.sources);
    let (_, _, px) = e.read_pixels(rd, RGBA, 0, 0, w as i32, h as i32);
    // bars 0: the whole frame against a reference PNG (8-bit, as a player shows it)
    if bars == 0 {
        let mut dec = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(&a[4])?)).read_info()?;
        let mut buf = vec![0u8; dec.output_buffer_size().unwrap_or(0)];
        let info = dec.next_frame(&mut buf)?;
        let (mut sum, mut n, mut diff) = ([0f64; 3], 0usize, [0f64; 3]);
        for (i, q) in buf[..info.buffer_size()].chunks_exact(3).enumerate() {
            let p = px[i];
            for k in 0..3 {
                let ours = (p[k].clamp(0.0, 1.0) * 255.0) as f64;
                sum[k] += q[k] as f64;
                diff[k] += ours - q[k] as f64;
            }
            n += 1;
        }
        // what the viewer shows (sRGB display, ACES view) against the reference
        let cfg = adam_ocio::find_config(None).ok_or_else(|| anyhow::anyhow!("no OCIO config"))?;
        let mut img: Vec<f32> = px.iter().flatten().copied().collect();
        adam_ocio::apply_display_parallel(&cfg, "sRGB - Display", "ACES 2.0 - SDR 100 nits (Rec.709)", &mut img)?;
        let mut shown = [0f64; 3];
        for (i, q) in buf[..info.buffer_size()].chunks_exact(3).enumerate() {
            for k in 0..3 {
                shown[k] += (img[i * 4 + k].clamp(0.0, 1.0) * 255.0) as f64 - q[k] as f64;
            }
        }
        println!("viewer (ACES sRGB view) - reference, mean difference {:?}", shown.map(|v| (v / n as f64 * 100.0).round() / 100.0));
        println!("mean reference {:?}", sum.map(|v| (v / n as f64 * 10.0).round() / 10.0));
        println!("mean difference (ours - reference) {:?}", diff.map(|v| (v / n as f64 * 100.0).round() / 100.0));
        return Ok(());
    }
    let bw = w as usize / bars;
    let mid: Vec<[f32; 4]> = (0..bars).map(|k| px[(h as usize / 2) * w as usize + k * bw + bw / 2]).collect();
    let cfg = adam_ocio::find_config(None).ok_or_else(|| anyhow::anyhow!("no OCIO config"))?;
    let views = [("sRGB - Display", "ACES 2.0 - SDR 100 nits (Rec.709)"), ("Rec.1886 Rec.709 - Display", "ACES 2.0 - SDR 100 nits (Rec.709)")];
    let mut shown: Vec<(String, Vec<f32>)> = Vec::new();
    for (d, v) in views {
        let mut img: Vec<f32> = mid.iter().flatten().copied().collect();
        adam_ocio::apply_display_parallel(&cfg, d, v, &mut img)?;
        shown.push((format!("OCIO {d}"), img.chunks(4).map(|p| p[1]).collect()));
    }
    // as the viewer does it: the baked 3D LUT behind its log2 shaper, sampled trilinearly
    let od = adam_ocio::OcioDisplay::open(Path::new(&cfg))?;
    let lut = od.bake("sRGB - Display", "ACES 2.0 - SDR 100 nits (Rec.709)", 65)?;
    let (lo, hi) = (adam_ocio::SHAPER_LO, adam_ocio::SHAPER_HI);
    let n = lut.size as usize;
    let at = |r: usize, g: usize, b: usize| lut.data[((b * n + g) * n + r) * 4 + 1];
    let viewer: Vec<f32> = mid
        .iter()
        .map(|p| {
            let t = [0, 1, 2].map(|k| ((p[k].max(lo.exp2()).log2() - lo) / (hi - lo)).clamp(0.0, 1.0) * (n - 1) as f32);
            let i = t.map(|v| (v.floor() as usize).min(n - 2));
            let f = [0, 1, 2].map(|k| t[k] - i[k] as f32);
            let mut v = 0.0;
            for c in 0..8 {
                let (dr, dg, db) = (c & 1, (c >> 1) & 1, (c >> 2) & 1);
                let w = (if dr == 1 { f[0] } else { 1.0 - f[0] }) * (if dg == 1 { f[1] } else { 1.0 - f[1] }) * (if db == 1 { f[2] } else { 1.0 - f[2] });
                v += w * at(i[0] + dr, i[1] + dg, i[2] + db);
            }
            v
        })
        .collect();
    shown.push(("viewer (LUT 65, sRGB - Display)".into(), viewer));
    let mut img: Vec<f32> = mid.iter().flatten().copied().collect();
    adam_render::icc::apply(adam_render::icc::SRGB_TEXTURE, &mut img);
    shown.push(("sRGB simple".into(), img.chunks(4).map(|p| p[1]).collect()));
    println!("{w}×{h}, space {:?}", over.map(|s| s.label()));
    print!("{:<34}", "file (8-bit code)");
    for k in 0..bars {
        print!("{:>6}", [16, 32, 64, 96, 128, 160, 192, 224, 255].get(k).copied().unwrap_or(0));
    }
    println!();
    print!("{:<34}", "ACEScg read (green)");
    for p in &mid {
        print!("{:>6.3}", p[1]);
    }
    println!();
    for (name, v) in &shown {
        print!("{name:<34}");
        for x in v {
            print!("{:>6.0}", x.clamp(0.0, 1.0) * 255.0);
        }
        println!();
    }
    Ok(())
}
