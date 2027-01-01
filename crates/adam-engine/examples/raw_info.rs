//! Metadata of a RAW as decoded by gear_raw.dll.
//! `raw_info file.raw...` (gear_raw.dll next to this exe or in PATH)
fn main() -> anyhow::Result<()> {
    for p in std::env::args().skip(1) {
        let t = std::time::Instant::now();
        let raw = gear_raw_loader::decode(std::path::Path::new(&p))?;
        println!("{p}: decoded in {:.2} s", t.elapsed().as_secs_f32());
        println!("  camera {} / {} ({})", raw.make, raw.model, raw.clean_model);
        println!("  {}x{} cpp {} layout {:?} cfa {}x{} {:?}", raw.raw_width, raw.raw_height, raw.raw_cpp, raw.layout, raw.cfa_width, raw.cfa_height, raw.cfa);
        println!("  black {:?}", raw.black);
        println!("  white {:?}", raw.white_level);
        println!("  wb {:?}", raw.wb_coeffs);
        println!("  crop {:?} active {:?}", raw.crop_area, raw.active_area);
        println!("  matrix (illuminant {}, from file {}) {:?}", raw.color_matrix_illuminant, raw.has_color_matrix, raw.xyz_to_cam);
        println!("  exif orientation {} iso {} exposure {:?} f {:?}", raw.orientation, raw.iso, raw.exposure, raw.fnumber);
        match &raw.pixels {
            gear_raw_loader::RawPixels::U16(v) => println!("  u16 data: {} values, max {}", v.len(), v.iter().max().unwrap_or(&0)),
            gear_raw_loader::RawPixels::F32(v) => println!("  f32 data: {} values", v.len()),
        }
    }
    Ok(())
}
