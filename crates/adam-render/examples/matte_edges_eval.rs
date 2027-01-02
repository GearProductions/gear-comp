//! matte_edges_eval: the Matte node's output (edge refinement included) against DAVIS 2017's true
//! mattes. Each object is followed from one click on the first frame (as matte_bench, the
//! mattes kept in `<out dir>/mattes` and reused by later runs), then the node renders every
//! frame at each "edge detail" value given; prints the mean overlap per shot and in all.
//! usage: matte_edges_eval <model dir> <DAVIS dir> <out dir> [shots, comma separated | val]
//!        [edge details, comma separated: 0,1]
mod matte_helper;

use adam_engine::{MatteObject, MatteParams, NodeKind};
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

/// The pixel of `m` farthest from its edge (coarse grid).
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
            (i, edge.iter().map(|(ex, ey)| (ex - x).pow(2) + (ey - y).pow(2)).min().unwrap_or(0))
        })
        .max_by_key(|(_, d)| *d)
        .map(|(i, _)| (i % w, i / w))
}

/// Overlap of a soft matte with the (soft) truth: Σ min / Σ max (1 when both are empty).
fn soft_j(m: &[f32], t: &[f32]) -> f32 {
    let (mut i, mut u) = (0f32, 0f32);
    for (a, &b) in m.iter().zip(t) {
        let a = a.clamp(0.0, 1.0);
        i += a.min(b);
        u += a.max(b);
    }
    if u == 0.0 {
        1.0
    } else {
        i / u
    }
}

/// The truth's edge: soft pixels, and every pixel within `r` of where it turns from out to in
/// (the overlap measured there only shows how well the edges are drawn).
fn edge_band(t: &[f32], w: usize, h: usize, r: usize) -> Vec<bool> {
    // integral image of the hard truth
    let mut sum = vec![0u32; (w + 1) * (h + 1)];
    for y in 0..h {
        let mut row = 0u32;
        for x in 0..w {
            row += (t[y * w + x] > 0.5) as u32;
            sum[(y + 1) * (w + 1) + x + 1] = sum[y * (w + 1) + x + 1] + row;
        }
    }
    (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let (x0, y0, x1, y1) = (x.saturating_sub(r), y.saturating_sub(r), (x + r + 1).min(w), (y + r + 1).min(h));
            let n = sum[y1 * (w + 1) + x1] + sum[y0 * (w + 1) + x0] - sum[y0 * (w + 1) + x1] - sum[y1 * (w + 1) + x0];
            let area = ((x1 - x0) * (y1 - y0)) as u32;
            (n > 0 && n < area) || (t[i] > 0.01 && t[i] < 0.99)
        })
        .collect()
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let (model, davis, out) = (Path::new(&a[1]), PathBuf::from(&a[2]), PathBuf::from(&a[3]));
    let shots: Vec<String> = match a.get(4).map(String::as_str) {
        None | Some("val") => std::fs::read_to_string(davis.join("ImageSets/2017/val.txt"))?.lines().map(str::to_owned).filter(|s| !s.is_empty()).collect(),
        Some(s) => s.split(',').map(str::to_owned).collect(),
    };
    let details: Vec<f32> = a.get(5).map_or("0,1", String::as_str).split(',').map(|s| s.parse()).collect::<Result<_, _>>()?;
    std::fs::create_dir_all(out.join("mattes"))?;
    let (mut e, _, _) = adam_render::headless_engine(2000)?;
    let mut m: Option<adam_matte::Model> = None;
    let mut all = vec![Vec::new(); details.len()];
    let mut band_all = vec![Vec::new(); details.len()];
    for shot in &shots {
        let jd = davis.join("JPEGImages/480p").join(shot);
        let ad = davis.join("Annotations/480p").join(shot);
        let mut names: Vec<PathBuf> = std::fs::read_dir(&jd)?.filter_map(|e| e.ok()).map(|e| e.path()).collect();
        names.sort();
        // a set with soft truths (Alpha/<shot> for one object, Alpha/<shot>_<k> for several;
        // 16-bit grey, the object's alpha), or DAVIS's annotations (one colour per object)
        let soft_dirs: Vec<PathBuf> = if davis.join("Alpha").join(shot).is_dir() {
            vec![davis.join("Alpha").join(shot)]
        } else {
            (1..=20).map(|k| davis.join("Alpha").join(format!("{shot}_{k}"))).take_while(|d| d.is_dir()).collect()
        };
        let read_soft = |d: &Path| -> anyhow::Result<Vec<Vec<f32>>> {
            Ok(names.iter().map(|p| image::open(d.join(p.file_stem().unwrap()).with_extension("png")).map(|i| i.to_luma16().pixels().map(|p| p.0[0] as f32 / 65535.0).collect())).collect::<Result<_, _>>()?)
        };
        let soft: Option<Vec<Vec<Vec<f32>>>> = if soft_dirs.is_empty() { None } else { Some(soft_dirs.iter().map(|d| read_soft(d)).collect::<anyhow::Result<_>>()?) };
        let ids: Vec<Vec<[u8; 3]>> = match soft {
            Some(_) => Vec::new(),
            None => names.iter().map(|p| image::open(ad.join(p.file_stem().unwrap()).with_extension("png")).map(|i| i.to_rgb8().pixels().map(|p| p.0).collect())).collect::<Result<_, _>>()?,
        };
        let objects: Vec<u8> = if let Some(s) = &soft { (1..=s.len() as u8).collect() } else { (1..=20u8).filter(|&o| ids[0].contains(&voc(o))).collect() };
        let (src, keep) = e.read_file(&names[0])?;
        let rd = e.graph.add(shot, NodeKind::read(src, keep), vec![], [0.0, 0.0]);
        for obj in objects {
            let truth: Vec<Vec<f32>> = match &soft {
                Some(t) => t[obj as usize - 1].clone(),
                None => ids.iter().map(|f| f.iter().map(|&c| (c == voc(obj)) as u8 as f32).collect()).collect(),
            };
            // GEAR_COMP_EVAL_SKY=1: the objects keyed against the sky (the "sky through branches" setting)
            let sky = std::env::var_os("GEAR_COMP_EVAL_SKY").is_some();
            let file = out.join("mattes").join(format!("{shot}_{obj}{}.gcmatte", if sky { "_sky" } else { "" }));
            if !file.is_file() {
                let mm = match &mut m {
                    Some(mm) => mm,
                    None => {
                        matte_helper::register()?;
                        m.insert(adam_matte::Model::load(model)?)
                    }
                };
                let mut tr = adam_matte::Tracker::new(names.len());
                for i in 0..names.len() {
                    e.set_frame(i as i32);
                    let (fw, fh) = e.graph.size(rd, &e.sources);
                    let level = adam_engine::matte::read_level_for(fw, fh, adam_matte::image::MATTE_LONG as u32);
                    let (w, h, px) = e.read_level(rd, level);
                    let (w, h) = (w as usize, h as usize);
                    let rgb: Vec<f32> = px.iter().flat_map(|c| [c[0], c[1], c[2]]).collect();
                    let img = adam_matte::prepare(&px, w, h);
                    let f = mm.encode(&img)?;
                    let o = if i == 0 {
                        let hard: Vec<bool> = truth[0].iter().map(|v| *v > 0.5).collect();
                        let Some((x, y)) = deepest(&hard, w, h) else { anyhow::bail!("{shot}: no object {obj}") };
                        tr.click(mm, 0, &img, &f, &[[x as f32 + 0.5, y as f32 + 0.5, 1.0]])?
                    } else {
                        tr.follow(mm, i as i32, &f, false)?
                    };
                    let matte = adam_matte::matte_from_logits(&o.low, &img);
                    if sky {
                        let disp: Vec<f32> = rgb.chunks_exact(3).flat_map(|c| adam_matte::image::to_display([c[0], c[1], c[2], 1.0])).collect();
                        if let Some(k) = adam_matte::sky::key(&disp, &matte, img.mw, img.mh) {
                            e.mattes.set(&file, i as i32, img.mw as u32, img.mh as u32, &k, None);
                            continue;
                        }
                    }
                    let (cw, ch, colours) = adam_matte::image::colour_maps(&rgb, &matte, img.mw, img.mh);
                    let mixed = adam_matte::image::mix_map(&rgb, img.mw, img.mh, cw, ch, &colours);
                    e.mattes.set(&file, i as i32, img.mw as u32, img.mh as u32, &matte, Some(&adam_engine::EdgeMaps { cw: cw as u32, ch: ch as u32, colours: &colours, mixed: &mixed }));
                }
                e.mattes.save(&file)?;
            }
            let mut line = format!("{shot} #{obj}:");
            for (k, &d) in details.iter().enumerate() {
                let mut ob = MatteObject { file: file.display().to_string(), edges: d, ..Default::default() };
                // GEAR_COMP_EVAL_REACH: the "reach" setting (default: the node's)
                if let Some(r) = std::env::var("GEAR_COMP_EVAL_REACH").ok().and_then(|v| v.parse().ok()) {
                    ob.reach = r;
                }
                let mt = e.graph.add("Matte", NodeKind::Matte(Box::new(MatteParams { objects: vec![ob], output: 2, ..Default::default() })), vec![Some(rd)], [0.0, 100.0]);
                let (mut js, mut es) = (Vec::new(), Vec::new());
                // first and last frames aside, as DAVIS does
                for i in 1..names.len().saturating_sub(1) {
                    e.set_frame(i as i32);
                    e.graph.rehash(&e.sources);
                    let (w, h) = e.graph.size(mt, &e.sources);
                    let (_, _, px) = e.read_pixels(mt, adam_engine::RGBA, 0, 0, w as i32, h as i32);
                    let alpha: Vec<f32> = px.iter().map(|p| p[3]).collect();
                    debug_assert_eq!(alpha.len(), (w * h) as usize);
                    // GEAR_COMP_EVAL_DUMP_ALL=<dir>: every frame's matte as 16-bit PNG (dir/<shot>_<object>/)
                    if let Ok(dir) = std::env::var("GEAR_COMP_EVAL_DUMP_ALL") {
                        let d = Path::new(&dir).join(format!("{shot}_{obj}"));
                        std::fs::create_dir_all(&d)?;
                        let g: Vec<u16> = alpha.iter().map(|v| (v.clamp(0.0, 1.0) * 65535.0) as u16).collect();
                        image::ImageBuffer::<image::Luma<u16>, _>::from_raw(w, h, g).unwrap().save(d.join(format!("{i:05}.png")))?;
                    }
                    // GEAR_COMP_EVAL_DUMP=<frame>: that frame's matte as a PNG beside the mattes
                    if std::env::var("GEAR_COMP_EVAL_DUMP").ok().and_then(|v| v.parse::<usize>().ok()) == Some(i) {
                        let g: Vec<u8> = alpha.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0) as u8).collect();
                        image::GrayImage::from_raw(w, h, g).unwrap().save(out.join(format!("{shot}_{obj}_{i}_edges{d}.png")))?;
                    }
                    js.push(soft_j(&alpha, &truth[i]));
                    let band = edge_band(&truth[i], w as usize, h as usize, (w.max(h) / 200).max(2) as usize);
                    let pick = |v: &[f32]| v.iter().zip(&band).filter(|(_, b)| **b).map(|(v, _)| *v).collect::<Vec<f32>>();
                    es.push(soft_j(&pick(&alpha), &pick(&truth[i])));
                }
                e.graph.remove(mt);
                let mean = js.iter().sum::<f32>() / js.len().max(1) as f32;
                let edge = es.iter().sum::<f32>() / es.len().max(1) as f32;
                line += &format!(" edges {d}: {mean:.3} (edge band {edge:.3})");
                all[k].push(mean);
                band_all[k].push(edge);
            }
            println!("{line}");
        }
        e.graph.remove(rd);
    }
    println!("\n== {} objects", all[0].len());
    for (k, d) in details.iter().enumerate() {
        println!("edge detail {d}: mean J {:.3}, on the edges {:.3}", all[k].iter().sum::<f32>() / all[k].len().max(1) as f32, band_all[k].iter().sum::<f32>() / band_all[k].len().max(1) as f32);
    }
    Ok(())
}
