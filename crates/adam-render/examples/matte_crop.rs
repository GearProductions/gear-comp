//! matte_crop: a crop of a node at full resolution from a scene, its colour and its alpha side
//! by side → .ppm (y down)
//! `matte_crop scene.gcomp NAME x y size out.ppm`
use adam_engine::RGBA;
use std::path::Path;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let (mut e, _, _) = adam_render::headless_engine(14000)?;
    adam_render::load_scene(&mut e, Path::new(&a[1]))?;
    let n = e.graph.ids().find(|&i| e.graph.get(i).unwrap().name == a[2]).expect("node");
    let (x, y, s): (i32, i32, i32) = (a[3].parse()?, a[4].parse()?, a[5].parse()?);
    let (w, h, px) = e.read_pixels(n, RGBA, x, y, x + s, y + s);
    let (w, h) = (w as usize, h as usize);
    let g = |v: f32| (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8;
    let mut out = format!("P6\n{} {h}\n255\n", 2 * w).into_bytes();
    for r in 0..h {
        for c in 0..w {
            let p = px[r * w + c];
            out.extend([g(p[0]), g(p[1]), g(p[2])]);
        }
        for c in 0..w {
            let v = (px[r * w + c][3].clamp(0.0, 1.0) * 255.0) as u8;
            out.extend([v, v, v]);
        }
    }
    std::fs::write(&a[6], out)?;
    println!("{w} × {h} → {}", a[6]);
    Ok(())
}
