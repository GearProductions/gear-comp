//! The edges refined by colour on a real frame: one click, the model's matte, its colour maps,
//! then crops at full resolution (the frame, the model's matte, the refined one), refined as
//! the Matte node's kernel does.
//! usage: matte_refine <model dir> <frame.png> <x> <y (down)> <out dir> <band share> [x0,y0,size]...
use adam_matte::image::CELL_VALUES as CV;
use std::path::PathBuf;

fn srgb_to_linear(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn bilinear(p: &[f32], c: usize, w: usize, h: usize, nx: f32, ny: f32, k: usize) -> f32 {
    let u = (nx * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
    let t = (ny * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
    let (x0, y0) = (u.floor() as usize, t.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (fx, fy) = (u - x0 as f32, t - y0 as f32);
    let at = |x: usize, y: usize| p[(y * w + x) * c + k];
    let top = at(x0, y0) + (at(x1, y0) - at(x0, y0)) * fx;
    let bot = at(x0, y1) + (at(x1, y1) - at(x0, y1)) * fx;
    top + (bot - top) * fy
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let (model, frame, x, y, out, share) = (&a[1], &a[2], a[3].parse::<f32>()?, a[4].parse::<f32>()?, PathBuf::from(&a[5]), a[6].parse::<f32>()?);
    std::fs::create_dir_all(&out)?;
    let mut reader = image::ImageReader::open(frame)?;
    reader.no_limits();
    let im = reader.decode()?.to_rgb8();
    let (w, h) = (im.width() as usize, im.height() as usize);
    let disp: Vec<f32> = im.as_raw().iter().map(|&v| v as f32 / 255.0).collect();
    // read as the window does: the pyramid level whose long side is still 2048 or more
    let mut s = 1usize;
    while w.max(h) / (s * 2) >= adam_matte::image::MATTE_LONG {
        s *= 2;
    }
    let (rw, rh) = (w / s, h / s);
    let small = adam_matte::image::resize(&disp, 3, w, h, rw, rh);
    let img = adam_matte::prepare_display(small.clone(), rw, rh);
    let mut m = adam_matte::Model::load(std::path::Path::new(model))?;
    let f = m.encode(&img)?;
    let mut tr = adam_matte::Tracker::new(1);
    let o = tr.click(&mut m, 0, &img, &f, &[[x / s as f32, y / s as f32, 1.0]])?;
    let matte = adam_matte::matte_from_logits(&o.low, &img);
    let (mw, mh) = (img.mw, img.mh);
    let lin: Vec<f32> = adam_matte::image::resize(&small, 3, rw, rh, mw, mh).iter().map(|&v| srgb_to_linear(v.clamp(0.0, 1.0))).collect();
    let t = std::time::Instant::now();
    let (cw, ch, maps) = adam_matte::image::colour_maps(&lin, &matte, mw, mh);
    println!("matte {mw}x{mh}, colour maps {cw}x{ch} in {:?}", t.elapsed());
    let hard: Vec<f32> = matte.iter().map(|&v| (v > 0.5) as u32 as f32).collect();
    let r = ((share * mw.max(mh) as f32).round() as usize).max(1);
    // where the colours decide: mixed places, within reach of the object
    let mix = adam_matte::image::mix_map(&lin, mw, mh, cw, ch, &maps);
    let reach = adam_matte::image::box_mean(&hard, mw, mh, r);
    let band: Vec<f32> = mix.iter().zip(&reach).map(|(m, t)| m * (t * 20.0).clamp(0.0, 1.0)).collect();
    // outside the zone, the model's matte firmed up (its soft fuzz far from the edges)
    let firm = |c: f32| { let t = ((c - 0.3) / 0.4).clamp(0.0, 1.0); t * t * (3.0 - 2.0 * t) };
    let srgb = |v: u8| srgb_to_linear(v as f32 / 255.0);
    let crops: Vec<[usize; 3]> = a[7..].iter().map(|c| {
        let v: Vec<usize> = c.split(',').map(|n| n.parse().unwrap()).collect();
        [v[0], v[1], v[2]]
    }).collect();
    for (ci, [x0, y0, size]) in crops.iter().enumerate() {
        let mut rgb = image::RgbImage::new(*size as u32 * 3, *size as u32);
        for py in 0..*size {
            for px in 0..*size {
                let (fx, fy) = ((x0 + px).min(w - 1), (y0 + py).min(h - 1));
                let src = im.get_pixel(fx as u32, fy as u32).0;
                // the colour averaged over 3 × 3 pixels (the image's grain)
                let mut c = [0f32; 3];
                for (dx, dy) in (0..9).map(|k| (k % 3, k / 3)) {
                    let q = im.get_pixel((fx + dx).saturating_sub(1).min(w - 1) as u32, (fy + dy).saturating_sub(1).min(h - 1) as u32).0;
                    for k in 0..3 {
                        c[k] += srgb(q[k]) / 9.0;
                    }
                }
                let (nx, ny) = ((fx as f32 + 0.5) / w as f32, (fy as f32 + 0.5) / h as f32);
                let coarse = bilinear(&matte, 1, mw, mh, nx, ny, 0);
                let e = bilinear(&band, 1, mw, mh, nx, ny, 0);
                let cell: Vec<f32> = (0..CV).map(|k| bilinear(&maps, CV, cw, ch, nx, ny, k)).collect();
                let (al, trust) = adam_matte::image::colour_share(c, &cell);
                // MATTE_REFINE_PROBE=x,y: the colour there and the colour maps around it
                if std::env::var("MATTE_REFINE_PROBE").ok().as_deref() == Some(&format!("{fx},{fy}")) {
                    println!("probe {fx},{fy}: colour {c:?} share {al} trust {trust} zone {e}");
                    for k in 0..CV / 3 {
                        println!("  {} {k}: {:?}", if k < CV / 6 { "object" } else { "rest" }, &cell[k * 3..k * 3 + 3]);
                    }
                }
                let coarse = firm(coarse);
                let refined = coarse + (al - coarse) * e * trust;
                let g = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                rgb.put_pixel(px as u32, py as u32, image::Rgb(src));
                rgb.put_pixel((size + px) as u32, py as u32, image::Rgb([g(coarse); 3]));
                rgb.put_pixel((2 * size + px) as u32, py as u32, image::Rgb([g(refined); 3]));
                // MATTE_REFINE_DEBUG: the share (red), the trust (green) and the zone (blue)
                if std::env::var_os("MATTE_REFINE_DEBUG").is_some() {
                    rgb.put_pixel((size + px) as u32, py as u32, image::Rgb([g(al), g(trust), g(e)]));
                }
            }
        }
        rgb.save(out.join(format!("crop{ci}.png")))?;
    }
    // the whole frame small: the model's matte and the refined one at the matte's size
    let mut whole = image::RgbImage::new(mw as u32 * 2, mh as u32);
    for py in 0..mh {
        for px in 0..mw {
            let i = py * mw + px;
            let c = [lin[i * 3], lin[i * 3 + 1], lin[i * 3 + 2]];
            let (nx, ny) = ((px as f32 + 0.5) / mw as f32, (py as f32 + 0.5) / mh as f32);
            let cell: Vec<f32> = (0..CV).map(|k| bilinear(&maps, CV, cw, ch, nx, ny, k)).collect();
            let (al, trust) = adam_matte::image::colour_share(c, &cell);
            let refined = matte[i] + (al - matte[i]) * band[i] * trust;
            let g = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
            whole.put_pixel(px as u32, py as u32, image::Rgb([g(matte[i]); 3]));
            whole.put_pixel((mw + px) as u32, py as u32, image::Rgb([g(refined); 3]));
        }
    }
    whole.save(out.join("whole.png"))?;
    Ok(())
}
