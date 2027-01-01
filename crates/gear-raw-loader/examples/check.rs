//! Decodes every file of a folder through gear_raw.dll and prints a summary per file.
//! Usage: check [folder]   (gear_raw.dll next to this exe or in PATH)

use std::path::PathBuf;
use std::time::Instant;

use gear_raw_loader::{GearRaw, RawLayout};

fn main() -> anyhow::Result<()> {
    let dir = std::env::args().nth(1).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("RAW_test"));
    let lib = GearRaw::load()?;
    println!("library: {}", lib.path().display());
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.is_file()).collect();
    files.sort();
    let mut failures = 0;
    for f in &files {
        let name = f.file_name().unwrap().to_string_lossy();
        let t = Instant::now();
        match lib.decode(f) {
            Ok(r) => {
                let n = r.pixels.len();
                let mean = (0..n).map(|i| r.pixels.get_f32(i) as f64).sum::<f64>() / n.max(1) as f64;
                let cfa: String = r.cfa.iter().map(|c| ['R', 'G', 'B', 'E'].get(*c as usize).copied().unwrap_or('?')).collect();
                println!("{name}: {} {} | {}x{} cpp {} at ({},{}) raw {}x{}x{} | {:?} {} | bps {} | cfa {}x{} {} | white {:?} | black {}x{}x{} {:?} | crop {:?} | wb {:?} | M[0] {:?} (ill {}{}) | orient {} | iso {} exp {:?} f {:?} | mean {:.4} | {:.2}s",
                    r.make, r.model, r.width, r.height, r.cpp, r.buffer_x, r.buffer_y, r.raw_width, r.raw_height, r.raw_cpp,
                    r.layout, match r.pixels { gear_raw_loader::RawPixels::U16(_) => "u16", _ => "f32" }, r.bits_per_sample,
                    r.cfa_width, r.cfa_height, cfa, r.white_level, r.black.width, r.black.height, r.black.cpp,
                    &r.black.values[..r.black.values.len().min(4)], r.crop_area.or(r.active_area), r.wb_coeffs, r.xyz_to_cam[0],
                    r.color_matrix_illuminant, if r.has_color_matrix { "" } else { ", identity" }, r.orientation, r.iso, r.exposure, r.fnumber, mean,
                    t.elapsed().as_secs_f32());
                if r.layout == RawLayout::LinearRgb {
                    let mut s = [0f64; 3];
                    for (i, v) in (0..n).map(|i| r.pixels.get_f32(i)).enumerate() {
                        s[i % 3] += v as f64;
                    }
                    let px = (n / 3).max(1) as f64;
                    println!("    mean RGB {:.4} {:.4} {:.4}", s[0] / px, s[1] / px, s[2] / px);
                }
            }
            Err(e) => {
                failures += 1;
                println!("{name}: ERROR {e:#}");
            }
        }
    }
    println!("{} files, {failures} failures", files.len());
    Ok(())
}
