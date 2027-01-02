//! format_plugins [file]...: the format plugins this build finds (the `plugins` folder beside
//! the program, then `GEAR_COMP_PLUGINS`), the libraries it skipped and why, and for each file given
//! what the engine makes of it: a plugin's clip with its details, or not.
//!
//!   $env:GEAR_COMP_PLUGINS = "D:\tools\my_format.dll"
//!   cargo run --release -p adam-engine --example format_plugins -- D:\clips\shot.xyz
//!
//! With `--frame N` after a file, that frame is read and its mean colour printed (linear
//! ACEScg). With `--level L` after that, it is read as the engine reads it for a proxy or for
//! playback: reduced L times (1: half), by the plugin when it reads reduced sizes itself, else
//! from the mosaic. With `--npy out.npy` after that, the frame is also written as a NumPy array (float32,
//! height x width x 4, top row first), to compare it with another program's. No graphics card
//! is used.

use adam_engine::format_plugins;
use std::path::Path;

fn main() {
    let st = format_plugins::status();
    println!("{} format plugin(s) loaded", st.loaded.len());
    for p in st.loaded {
        println!("  {} {}, interface {}: {} ({})", p.name, p.version, p.interface, p.extensions.join(", "), p.path.display());
    }
    for (path, why) in st.skipped {
        println!("  skipped {}: {why}", path.display());
    }
    if st.loaded.is_empty() {
        println!("  looked in: {}", st.places.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", "));
    }
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let file = &args[i];
        i += 1;
        let frame = if args.get(i).map(String::as_str) == Some("--frame") {
            i += 2;
            args.get(i - 1).and_then(|f| f.parse::<i32>().ok())
        } else {
            None
        };
        println!("{file}");
        if !adam_engine::is_kit_clip(file) {
            println!("  not a plugin's clip{}", if adam_engine::is_video_path(file) { " (left to the movie decoders)" } else { "" });
            continue;
        }
        match adam_engine::clip_summary(file) {
            Ok(_) => {
                for (k, v) in adam_engine::clip_details(file) {
                    println!("  {k}: {v}");
                }
            }
            Err(e) => {
                println!("  error: {e:#}");
                continue;
            }
        }
        let Some(frame) = frame else { continue };
        let level = if args.get(i).map(String::as_str) == Some("--level") {
            i += 2;
            args.get(i - 1).and_then(|l| l.parse::<u32>().ok()).unwrap_or(0).min(8)
        } else {
            0
        };
        let npy = if args.get(i).map(String::as_str) == Some("--npy") {
            i += 2;
            args.get(i - 1).cloned()
        } else {
            None
        };
        let t0 = std::time::Instant::now();
        let read = if level == 0 {
            adam_engine::KitClip::open(Path::new(file)).and_then(|mut k| k.frame(frame))
        } else {
            match format_plugins::lookup(Path::new(file)) {
                format_plugins::Lookup::Clip(c) => {
                    let d = 1u32 << level;
                    c.frame_level(frame, level, (c.width.div_ceil(d).max(1), c.height.div_ceil(d).max(1)))
                }
                format_plugins::Lookup::Broken(e) => Err(anyhow::anyhow!(e)),
                format_plugins::Lookup::NotMine => Err(anyhow::anyhow!("not a plugin's clip")),
            }
        };
        // (the read alone: the mean below takes its own time on a large frame)
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        match read {
            Ok((w, h, rgba)) => {
                let n = (w as f64 * h as f64).max(1.0);
                let mean: [f64; 3] = std::array::from_fn(|c| rgba.chunks_exact(4).map(|p| p[c] as f64).sum::<f64>() / n);
                println!(
                    "  frame {frame}{}: {w} × {h}, mean {:.5} {:.5} {:.5}, read in {:.0} ms",
                    if level > 0 { format!(" at level {level}") } else { String::new() },
                    mean[0],
                    mean[1],
                    mean[2],
                    ms
                );
                if let Some(out) = npy {
                    match write_npy(Path::new(&out), w, h, &rgba) {
                        Ok(()) => println!("  written to {out}"),
                        Err(e) => println!("  {out}: {e}"),
                    }
                }
            }
            Err(e) => println!("  frame {frame}: error: {e:#}"),
        }
    }
}

/// A float RGBA picture as a NumPy file (version 1.0, little-endian float32, C order).
fn write_npy(path: &Path, w: u32, h: u32, rgba: &[f32]) -> std::io::Result<()> {
    use std::io::Write;
    let mut header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({h}, {w}, 4), }}");
    // the magic, version and length take 10 bytes: the data starts on a multiple of 64
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(b"\x93NUMPY\x01\x00")?;
    f.write_all(&(header.len() as u16).to_le_bytes())?;
    f.write_all(header.as_bytes())?;
    for v in rgba {
        f.write_all(&v.to_le_bytes())?;
    }
    f.flush()
}
