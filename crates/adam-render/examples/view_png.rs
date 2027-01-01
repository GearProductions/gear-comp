//! Raw rgba f32 image (ACEScg) → reduced PNG, through the viewer's OCIO view or straight sRGB.
//! `view_png in.f32 width height out.png ocio|srgb|raw [reduction]`
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (w, h): (usize, usize) = (a[2].parse().unwrap(), a[3].parse().unwrap());
    let red: usize = a.get(6).and_then(|v| v.parse().ok()).unwrap_or(8);
    let b = std::fs::read(&a[1]).unwrap();
    let full: &[f32] = bytemuck::cast_slice(&b);
    let (ow, oh) = (w / red, h / red);
    let mut img = vec![0f32; ow * oh * 4];
    for y in 0..oh {
        for x in 0..ow {
            let i = ((y * red) * w + x * red) * 4;
            img[(y * ow + x) * 4..(y * ow + x) * 4 + 4].copy_from_slice(&full[i..i + 4]);
        }
    }
    match a[5].as_str() {
        "ocio" => {
            let cfg = adam_ocio::find_config(None).unwrap();
            adam_ocio::apply_display_parallel(&cfg, "Rec.1886 Rec.709 - Display", "ACES 2.0 - SDR 100 nits (Rec.709)", &mut img).unwrap();
        }
        "srgb" => adam_render::icc::apply(adam_render::icc::SRGB_TEXTURE, &mut img),
        _ => {}
    }
    let px: Vec<u8> = img.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]].map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8)).collect();
    let f = std::fs::File::create(&a[4]).unwrap();
    let mut e = png::Encoder::new(std::io::BufWriter::new(f), ow as u32, oh as u32);
    e.set_color(png::ColorType::Rgb);
    e.set_depth(png::BitDepth::Eight);
    e.write_header().unwrap().write_image_data(&px).unwrap();
}
