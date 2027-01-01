//! camtrack_plate: the CameraTracker on a real plate, on the processor only (FFmpeg decoding,
//! no graphics card): automatic tracks over a range of frames, the camera solve, and a labelled
//! contact sheet (frames sampled along the range: the tracks' last positions, their trails, the
//! solved points reprojected) with the numbers beside it.
//!
//! cargo run --release -p adam-engine --example camtrack_plate -- <video> <first> <count> <out dir> [features]

use adam_engine::camtrack::{AutoSettings, AutoTracker, CameraTrackerParams};
use adam_engine::tracker::Region;
use std::io::Write;
use std::path::Path;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        anyhow::bail!("usage: camtrack_plate <video> <first frame> <frame count> <output folder> [features]");
    }
    let path = Path::new(&args[1]);
    let first: i32 = args[2].parse()?;
    let count: i32 = args[3].parse()?;
    let out = Path::new(&args[4]);
    let features: u32 = args.get(5).map(|s| s.parse()).transpose()?.unwrap_or(400);
    std::fs::create_dir_all(out)?;
    let name = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let mut reader = adam_video::Reader::open(path)?;
    let info = reader.info().clone();
    let (w, h) = (info.width, info.height);
    println!("{}: {} × {}, {} frames, {}", name, w, h, info.frames, info.codec);
    let params = CameraTrackerParams { features, ..Default::default() };
    let settings = AutoSettings::for_plate(&params, w, h);
    let mut at = AutoTracker::new(settings, h);
    let last = (first + count - 1).min(info.frames);
    let sheet_frames: Vec<i32> = (0..6).map(|i| first + (last - first) * i / 5).collect();
    let mut thumbs = Vec::new();
    let t0 = std::time::Instant::now();
    for f in first..=last {
        let raw = reader.frame(f)?;
        let rgba = raw.to_rgba();
        let luma: Vec<f32> = rgba.as_chunks::<4>().0.iter().map(|p| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).collect();
        let img = Region { x0: 0, y0: 0, w: w as i32, h: h as i32, data: luma };
        at.feed(f, &img, None);
        if sheet_frames.contains(&f) {
            thumbs.push((f, thumb(&rgba, w, h, 640)));
        }
        if (f - first) % 20 == 0 {
            println!("frame {f}: {} live tracks, {} in all", at.live(), at.tracks.len());
        }
    }
    let t_track = t0.elapsed().as_secs_f64();
    let mut cp = CameraTrackerParams { tracks: at.tracks, ..params };
    let raw_tracks = cp.tracks.len();
    let t1 = std::time::Instant::now();
    let solved = cp.run_solve(w, h);
    let t_solve = t1.elapsed().as_secs_f64();
    let mut report = std::fs::File::create(out.join(format!("{name}_{first}-{last}.txt")))?;
    writeln!(report, "{}: frames {first}-{last} ({} × {})", path.display(), w, h)?;
    writeln!(
        report,
        "tracking: {:.1} s, {raw_tracks} tracks, {} after cleaning (min length {}, jump {} px)",
        t_track,
        cp.tracks.len(),
        cp.min_length,
        cp.jump
    )?;
    let mut header = format!("{name}  FRAMES {first}-{last}  TRACKS {}", cp.tracks.len());
    match (&solved, &cp.solve) {
        (Ok(()), Some(s)) => {
            writeln!(
                report,
                "solve: {:.1} s, {} frames, rms {:.3} px, focal {:.1} px (35 mm equivalent {:.1} mm), k1 {:.4}, k2 {:.4}, {}",
                t_solve,
                s.poses.len(),
                s.rms,
                s.focal,
                s.focal * 36.0 / w as f64,
                s.k1,
                s.k2,
                if s.rotation_only { "rotation only" } else { "general motion" }
            )?;
            for l in &s.log {
                writeln!(report, "  {l}")?;
            }
            let solved_tracks = s.points.iter().filter(|p| p.is_some()).count();
            writeln!(report, "solved points: {solved_tracks}")?;
            writeln!(report, "frame errors (rms px):")?;
            for (f, e) in &s.frame_error {
                writeln!(report, "  {f}: {e:.3}")?;
            }
            header += &format!(
                "  SOLVED {}/{}  RMS {:.2} PX  FOCAL {:.0} PX  K1 {:.3}  {}",
                s.poses.len(),
                last - first + 1,
                s.rms,
                s.focal,
                s.k1,
                if s.rotation_only { "ROTATION" } else { "FREE MOVE" }
            );
        }
        _ => {
            let e = if let Err(e) = &solved { e.clone() } else { "no solve".into() };
            writeln!(report, "solve failed: {e}")?;
            header += "  SOLVE FAILED";
        }
    }
    println!("{header}");
    // contact sheet: 3 × 2 frames
    let tw = 640usize;
    let th = (h as usize * tw) / w as usize;
    let (cols, rows) = (3usize, 2usize);
    let (top, label) = (28usize, 20usize);
    let (sw, sh) = (cols * tw, top + rows * (th + label));
    let mut sheet = vec![[16u8, 16, 16]; sw * sh];
    let k = tw as f32 / w as f32;
    for (i, (f, img)) in thumbs.iter().enumerate() {
        let (ox, oy) = ((i % cols) * tw, top + (i / cols) * (th + label));
        for y in 0..th {
            for x in 0..tw {
                sheet[(oy + label + y) * sw + ox + x] = img[y * tw + x];
            }
        }
        text(&mut sheet, sw, ox + 6, oy + 6, &format!("FRAME {f}"), [230, 230, 230]);
        let mut dot = |x: f32, y_up: f32, r: i32, c: [u8; 3]| {
            let (px, py) = ((x * k) as i32, ((h as f32 - y_up) * k) as i32);
            for dy in -r..=r {
                for dx in -r..=r {
                    let (xx, yy) = (px + dx, py + dy);
                    if xx >= 0 && yy >= 0 && (xx as usize) < tw && (yy as usize) < th {
                        sheet[(oy + label + yy as usize) * sw + ox + xx as usize] = c;
                    }
                }
            }
        };
        for (ti, t) in cp.tracks.iter().enumerate() {
            let Some(p) = t.at(*f) else { continue };
            // trail over the last 10 frames
            for g in (f - 10).max(t.first)..*f {
                if let Some(q) = t.at(g) {
                    dot(q[0], q[1], 0, [60, 170, 90]);
                }
            }
            let solved = cp.solve.as_ref().and_then(|s| s.reproject(ti, *f));
            dot(p[0], p[1], 1, if solved.is_some() { [250, 210, 60] } else { [120, 120, 120] });
            if let Some(q) = solved {
                // the reprojected point: a small red cross
                let (cx, cy) = (q[0], q[1]);
                for d in -3..=3 {
                    dot(cx + d as f32 / k, cy, 0, [235, 60, 60]);
                    dot(cx, cy + d as f32 / k, 0, [235, 60, 60]);
                }
            }
        }
    }
    text(&mut sheet, sw, 6, 8, &header.to_uppercase(), [240, 240, 240]);
    let legend = "YELLOW: TRACK  RED CROSS: SOLVED POINT REPROJECTED  GREEN: LAST 10 FRAMES  GREY: NOT SOLVED";
    text(&mut sheet, sw, sw.saturating_sub(legend.len() * 6 + 8), 8, legend, [180, 180, 180]);
    let png_path = out.join(format!("{name}_{first}-{last}.png"));
    let file = std::fs::File::create(&png_path)?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), sw as u32, sh as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let bytes: Vec<u8> = sheet.iter().flatten().copied().collect();
    enc.write_header()?.write_image_data(&bytes)?;
    println!("{}", png_path.display());
    Ok(())
}

/// The frame scaled to `tw` wide (box average), display values clamped.
fn thumb(rgba: &[f32], w: u32, h: u32, tw: usize) -> Vec<[u8; 3]> {
    let th = (h as usize * tw) / w as usize;
    let s = w as f32 / tw as f32;
    let mut out = vec![[0u8; 3]; tw * th];
    for y in 0..th {
        for x in 0..tw {
            let (x0, y0) = ((x as f32 * s) as usize, (y as f32 * s) as usize);
            let (x1, y1) = ((((x + 1) as f32 * s) as usize).min(w as usize), (((y + 1) as f32 * s) as usize).min(h as usize));
            let mut acc = [0f32; 3];
            let mut n = 0.0;
            for yy in y0..y1.max(y0 + 1) {
                for xx in x0..x1.max(x0 + 1) {
                    let i = (yy * w as usize + xx) * 4;
                    for c in 0..3 {
                        acc[c] += rgba[i + c];
                    }
                    n += 1.0;
                }
            }
            out[y * tw + x] = acc.map(|v| ((v / n).clamp(0.0, 1.0) * 255.0) as u8);
        }
    }
    out
}

/// 5 × 7 capitals, digits and a few signs, one row of 5 bits per line.
fn glyph(c: char) -> [u8; 7] {
    match c {
        'A' => [14, 17, 17, 31, 17, 17, 17],
        'B' => [30, 17, 17, 30, 17, 17, 30],
        'C' => [14, 17, 16, 16, 16, 17, 14],
        'D' => [30, 17, 17, 17, 17, 17, 30],
        'E' => [31, 16, 16, 30, 16, 16, 31],
        'F' => [31, 16, 16, 30, 16, 16, 16],
        'G' => [14, 17, 16, 23, 17, 17, 15],
        'H' => [17, 17, 17, 31, 17, 17, 17],
        'I' => [14, 4, 4, 4, 4, 4, 14],
        'J' => [7, 2, 2, 2, 2, 18, 12],
        'K' => [17, 18, 20, 24, 20, 18, 17],
        'L' => [16, 16, 16, 16, 16, 16, 31],
        'M' => [17, 27, 21, 21, 17, 17, 17],
        'N' => [17, 17, 25, 21, 19, 17, 17],
        'O' => [14, 17, 17, 17, 17, 17, 14],
        'P' => [30, 17, 17, 30, 16, 16, 16],
        'Q' => [14, 17, 17, 17, 21, 18, 13],
        'R' => [30, 17, 17, 30, 20, 18, 17],
        'S' => [15, 16, 16, 14, 1, 1, 30],
        'T' => [31, 4, 4, 4, 4, 4, 4],
        'U' => [17, 17, 17, 17, 17, 17, 14],
        'V' => [17, 17, 17, 17, 17, 10, 4],
        'W' => [17, 17, 17, 21, 21, 21, 10],
        'X' => [17, 17, 10, 4, 10, 17, 17],
        'Y' => [17, 17, 10, 4, 4, 4, 4],
        'Z' => [31, 1, 2, 4, 8, 16, 31],
        '0' => [14, 17, 19, 21, 25, 17, 14],
        '1' => [4, 12, 4, 4, 4, 4, 14],
        '2' => [14, 17, 1, 2, 4, 8, 31],
        '3' => [31, 2, 4, 2, 1, 17, 14],
        '4' => [2, 6, 10, 18, 31, 2, 2],
        '5' => [31, 16, 30, 1, 1, 17, 14],
        '6' => [6, 8, 16, 30, 17, 17, 14],
        '7' => [31, 1, 2, 4, 8, 8, 8],
        '8' => [14, 17, 17, 14, 17, 17, 14],
        '9' => [14, 17, 17, 15, 1, 2, 12],
        '.' => [0, 0, 0, 0, 0, 12, 12],
        ':' => [0, 12, 12, 0, 12, 12, 0],
        '-' => [0, 0, 0, 31, 0, 0, 0],
        '/' => [1, 1, 2, 4, 8, 16, 16],
        '_' => [0, 0, 0, 0, 0, 0, 31],
        '%' => [24, 25, 2, 4, 8, 19, 3],
        _ => [0; 7],
    }
}

fn text(img: &mut [[u8; 3]], sw: usize, x: usize, y: usize, s: &str, c: [u8; 3]) {
    for (i, ch) in s.chars().enumerate() {
        let g = glyph(ch.to_ascii_uppercase());
        for (r, bits) in g.iter().enumerate() {
            for b in 0..5 {
                if bits & (16 >> b) != 0 {
                    let (px, py) = (x + i * 6 + b, y + r);
                    if px < sw && py * sw + px < img.len() {
                        img[py * sw + px] = c;
                    }
                }
            }
        }
    }
}
