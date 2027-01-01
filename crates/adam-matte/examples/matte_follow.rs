//! Follows an object through a folder of frames from one click and writes the masks' logits
//! (compared with the original model by scripts/matte/compare_rust.py).
//! usage: matte_follow <model dir> <frames dir> <frames> <x> <y> <out dir>
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let (model, frames, n, x, y, out) = (&a[1], &a[2], a[3].parse::<usize>()?, a[4].parse::<f32>()?, a[5].parse::<f32>()?, std::path::PathBuf::from(&a[6]));
    std::fs::create_dir_all(&out)?;
    let mut names: Vec<_> = std::fs::read_dir(frames)?.filter_map(|e| e.ok()).map(|e| e.path()).collect();
    names.sort();
    names.truncate(n);
    let t = Instant::now();
    let mut m = adam_matte::Model::load(std::path::Path::new(model))?;
    println!("load {:?}", t.elapsed());
    let mut tr = adam_matte::Tracker::new(n);
    for (i, p) in names.iter().enumerate() {
        let im = image::open(p)?.to_rgb8();
        let (w, h) = (im.width() as usize, im.height() as usize);
        let disp: Vec<f32> = im.as_raw().iter().map(|&v| v as f32 / 255.0).collect();
        let t = Instant::now();
        let img = adam_matte::prepare_display(disp, w, h);
        let tp = t.elapsed();
        if i == 0 {
            std::fs::write(out.join("in_000.bin"), img.model_in.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        }
        let t = Instant::now();
        let f = m.encode(&img)?;
        let te = t.elapsed();
        let t = Instant::now();
        let o = if i == 0 { tr.click(&mut m, 0, &img, &f, &[[x, y, 1.0]])? } else { tr.follow(&mut m, i as i32, &f, false)? };
        let ts = t.elapsed();
        let t = Instant::now();
        let matte = adam_matte::matte_from_logits(&o.low, &img);
        let tm = t.elapsed();
        std::fs::write(out.join(format!("low_{i:03}.bin")), o.low.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        if i == 0 || i == n - 1 {
            let g: Vec<u8> = matte.iter().map(|v| (v * 255.0) as u8).collect();
            image::GrayImage::from_raw(img.mw as u32, img.mh as u32, g).unwrap().save(out.join(format!("matte_{i:03}.png")))?;
        }
        println!("frame {i}: prepare {tp:?} encode {te:?} step {ts:?} refine {tm:?}");
    }
    Ok(())
}
