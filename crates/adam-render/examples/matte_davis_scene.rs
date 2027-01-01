//! Builds a scene to try the Matte node on DAVIS 2017 shots: per shot and object, the shot's
//! Read, a Matte already followed from one click on the first frame (as matte_bench does, with
//! the model's confidence, so its doubtful frames show red on the timeline), the object's true
//! matte (written as PNG frames) and a Merge "difference" of the two: white where the Matte is
//! wrong.
//! usage: matte_davis_scene <model dir> <DAVIS dir> <out dir> <shot:object,…>
mod matte_helper;

use adam_engine::{MatteObject, MatteParams, NodeKind, MERGE_OPS};
use std::path::{Path, PathBuf};

/// The DAVIS (PASCAL VOC) palette: object `id`'s colour in the annotations.
fn voc(id: u8) -> [u8; 3] {
    let (mut c, mut i) = ([0u8; 3], id);
    for j in 0..8 {
        for (k, v) in c.iter_mut().enumerate() {
            *v |= ((i >> k) & 1) << (7 - j);
        }
        i >>= 3;
    }
    c
}

/// The pixel of `m` farthest from its edge (brute force on a coarse grid, then exact nearby).
fn deepest(m: &[bool], w: usize, h: usize) -> Option<(usize, usize)> {
    let edge: Vec<(i32, i32)> = (0..w * h)
        .filter(|&i| {
            let (x, y) = (i % w, i / w);
            m[i] && (x == 0 || y == 0 || x + 1 == w || y + 1 == h || !m[i - 1] || !m[i + 1] || !m[i - w] || !m[i + w])
        })
        .map(|i| ((i % w) as i32, (i / w) as i32))
        .collect();
    (0..w * h)
        .filter(|&i| m[i] && (i % w) % 4 == 0 && (i / w) % 4 == 0)
        .map(|i| {
            let (x, y) = ((i % w) as i32, (i / w) as i32);
            let d = edge.iter().map(|(ex, ey)| (ex - x).pow(2) + (ey - y).pow(2)).min().unwrap_or(0);
            (i, d)
        })
        .max_by_key(|(_, d)| *d)
        .map(|(i, _)| (i % w, i / w))
}

fn main() -> anyhow::Result<()> {
    matte_helper::register()?;
    let a: Vec<String> = std::env::args().collect();
    let (model, davis, out) = (Path::new(&a[1]), PathBuf::from(&a[2]), PathBuf::from(&a[3]));
    let wanted: Vec<(String, u8)> = a[4].split(',').map(|s| s.split_once(':').map(|(s, o)| (s.to_string(), o.parse().unwrap_or(1))).unwrap_or((s.to_string(), 1))).collect();
    std::fs::create_dir_all(out.join("mattes"))?;
    let (mut e, _, _) = adam_render::headless_engine(2000)?;
    let mut m = adam_matte::Model::load(model)?;
    m.warm()?;
    let mut viewed = None;
    for (col, (shot, obj)) in wanted.iter().enumerate() {
        let jd = davis.join("JPEGImages/480p").join(shot);
        let ad = davis.join("Annotations/480p").join(shot);
        let gd = out.join("truth").join(format!("{shot}_{obj}"));
        std::fs::create_dir_all(&gd)?;
        let mut names: Vec<PathBuf> = std::fs::read_dir(&jd)?.filter_map(|e| e.ok()).map(|e| e.path()).collect();
        names.sort();
        let mut tr = adam_matte::Tracker::new(names.len());
        let file = format!("mattes/{shot}_{obj}.gcmatte");
        let path = out.join(&file);
        let mut ob = MatteObject { file: file.clone(), ..Default::default() };
        let colour = voc(*obj);
        // the shot as Gear Comp reads it (its working colours), as the Matte panel hands it over
        let x = col as f32 * 260.0;
        let (src, keep) = e.read_file(&names[0])?;
        let rd = e.graph.add(shot, NodeKind::read(src, keep), vec![], [x, 0.0]);
        let mut jsum = 0f32;
        for (i, p) in names.iter().enumerate() {
            e.set_frame(i as i32);
            let (fw, fh) = e.graph.size(rd, &e.sources);
            let level = adam_engine::matte::read_level_for(fw, fh, adam_matte::image::MATTE_LONG as u32);
            let (w, h, px) = e.read_level(rd, level);
            let (w, h) = (w as usize, h as usize);
            let rgb: Vec<f32> = px.iter().flat_map(|c| [c[0], c[1], c[2]]).collect();
            let img = adam_matte::prepare(&px, w, h);
            let f = m.encode(&img)?;
            let an = image::open(ad.join(p.file_stem().unwrap()).with_extension("png"))?.to_rgb8();
            let truth: Vec<bool> = an.pixels().map(|px| px.0 == colour).collect();
            image::GrayImage::from_raw(w as u32, h as u32, truth.iter().map(|&t| if t { 255 } else { 0 }).collect()).unwrap().save(gd.join(p.file_stem().unwrap()).with_extension("png"))?;
            let o = if i == 0 {
                let (x, y) = deepest(&truth, w, h).ok_or_else(|| anyhow::anyhow!("{shot}: object {obj} not on the first frame"))?;
                let (x, y) = (x as f32 + 0.5, y as f32 + 0.5);
                // stored y up, as the viewer's clicks
                ob.keys.insert(0, vec![[x, h as f32 - y, 1.0]]);
                tr.click(&mut m, 0, &img, &f, &[[x, y, 1.0]])?
            } else {
                let o = tr.follow(&mut m, i as i32, &f, false)?;
                ob.confidence.insert(i as i32, if o.present { (o.iou.clamp(0.0, 1.0) * 1000.0).round() / 1000.0 } else { -1.0 });
                o
            };
            let matte = adam_matte::matte_from_logits(&o.low, &img);
            if (img.mw, img.mh) == (w, h) {
                let i_ = matte.iter().zip(&truth).filter(|(m, t)| **m > 0.5 && **t).count();
                let u_ = matte.iter().zip(&truth).filter(|(m, t)| **m > 0.5 || **t).count();
                jsum += i_ as f32 / u_.max(1) as f32;
            }
            let (cw, ch, colours) = adam_matte::image::colour_maps(&rgb, &matte, img.mw, img.mh);
            let mixed = adam_matte::image::mix_map(&rgb, img.mw, img.mh, cw, ch, &colours);
            e.mattes.set(&path, i as i32, img.mw as u32, img.mh as u32, &matte, Some(&adam_engine::EdgeMaps { cw: cw as u32, ch: ch as u32, colours: &colours, mixed: &mixed }));
        }
        e.mattes.save(&path)?;
        let doubt = ob.confidence.values().filter(|c| **c < adam_engine::matte::MATTE_DOUBT).count();
        println!("{shot} object {obj}: {} frames, {doubt} doubtful, mean J {:.3}", names.len(), jsum / names.len() as f32);
        // the graph: one column per shot
        let mp = MatteParams { objects: vec![ob], output: 2, ..Default::default() };
        let mt = e.graph.add(&format!("Matte_{shot}"), NodeKind::Matte(Box::new(mp)), vec![Some(rd)], [x, 140.0]);
        let (gsrc, gkeep) = e.read_file(&gd.join("00000.png"))?;
        let gt = e.graph.add(&format!("truth_{shot}"), NodeKind::read(gsrc, gkeep), vec![], [x + 130.0, 140.0]);
        let diff = e.graph.add(&format!("errors_{shot}"), NodeKind::Merge, vec![Some(gt), Some(mt)], [x, 280.0]);
        if let Some(n) = e.graph.get_mut(diff) {
            n.params[0] = MERGE_OPS.iter().find(|o| o.1 == "difference").map(|o| o.0 as f32).unwrap_or(13.0);
            n.label = "white: Matte wrong".into();
        }
        viewed.get_or_insert(mt);
    }
    e.graph.set_viewed(viewed);
    let scene = out.join("davis_matte").with_extension(adam_core::scene::EXT);
    e.graph.save(&scene)?;
    println!("scene: {}", scene.display());
    Ok(())
}
