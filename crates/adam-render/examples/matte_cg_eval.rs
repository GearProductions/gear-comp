//! matte_cg_eval: the Matte node on CG renders, against their own Cryptomatte (a perfect true
//! matte of a hard object: a car, a part). Per shot of the list file, one line
//! `name | first frame's file | frames | selection` (selection: Cryptomatte patterns of the
//! crypto_obj layer, comma separated, `-pattern` removes); the object is followed from one
//! click on the first frame (mattes kept in `<out dir>/mattes`, reused), then the node renders
//! every frame at each "edge detail" given. An empty selection prints the shot's object names.
//! usage: matte_cg_eval <model dir> <list file> <out dir> [edge details: 0,1]
mod matte_helper;

use adam_engine::{MatteObject, MatteParams, NodeKind};
use std::path::{Path, PathBuf};

/// Level of the pyramid the overlap is measured at (half size).
const LEVEL: u32 = 1;

/// The pixel of `m` farthest from its edge (coarse grid).
fn deepest(m: &[bool], w: usize, h: usize) -> Option<(usize, usize)> {
    let edge: Vec<(i32, i32)> = (0..w * h)
        .filter(|&i| {
            let (x, y) = (i % w, i / w);
            m[i] && (x == 0 || y == 0 || x + 1 == w || y + 1 == h || !m[i - 1] || !m[i + 1] || !m[i - w] || !m[i + w])
        })
        .map(|i| ((i % w) as i32, (i / w) as i32))
        .collect();
    let step = (w.max(h) / 200).max(1);
    (0..w * h)
        .filter(|&i| m[i] && (i % w) % step == 0 && (i / w) % step == 0)
        .map(|i| {
            let (x, y) = ((i % w) as i32, (i / w) as i32);
            (i, edge.iter().map(|(ex, ey)| (ex - x).pow(2) + (ey - y).pow(2)).min().unwrap_or(0))
        })
        .max_by_key(|(_, d)| *d)
        .map(|(i, _)| (i % w, i / w))
}

/// Overlap of a soft matte with a soft truth: Σ min / Σ max (1 when both are empty).
fn soft_j(m: &[f32], t: &[f32]) -> f32 {
    let (mut i, mut u) = (0f32, 0f32);
    for (a, b) in m.iter().zip(t) {
        let (a, b) = (a.clamp(0.0, 1.0), b.clamp(0.0, 1.0));
        i += a.min(b);
        u += a.max(b);
    }
    if u == 0.0 {
        1.0
    } else {
        i / u
    }
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let (model, list, out) = (Path::new(&a[1]), std::fs::read_to_string(&a[2])?, PathBuf::from(&a[3]));
    let details: Vec<f32> = a.get(4).map_or("0,1", String::as_str).split(',').map(|s| s.parse()).collect::<Result<_, _>>()?;
    std::fs::create_dir_all(out.join("mattes"))?;
    let (mut e, _, _) = adam_render::headless_engine(6000)?;
    let mut m: Option<adam_matte::Model> = None;
    let mut all = vec![Vec::new(); details.len()];
    for line in list.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let f: Vec<&str> = line.split('|').map(str::trim).collect();
        let (name, first, count, selection) = (f[0], Path::new(f[1]), f[2].parse::<i32>()?, f.get(3).copied().unwrap_or(""));
        let (src, keep) = e.read_file(first)?;
        let rd = e.graph.add(name, NodeKind::read(src, keep), vec![], [0.0, 0.0]);
        let start = e.frame_range_of(rd).map_or(1, |r| r.0);
        if selection.is_empty() {
            for c in &e.sources[src].crypto {
                println!("{name} {}: {}", c.layer, c.entries.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>().join(", "));
            }
            e.graph.remove(rd);
            continue;
        }
        let frames: Vec<i32> = (start..start + count).collect();
        let truth_node = e.graph.add(
            "truth",
            NodeKind::Cryptomatte {
                layer: "crypto_obj".into(),
                selection: adam_engine::crypto_patterns(selection),
                matte_only: true,
                preview: false,
                strokes: Vec::new(),
                edge_colours: false,
            },
            vec![Some(rd)],
            [200.0, 0.0],
        );
        let truth: Vec<Vec<f32>> = frames
            .iter()
            .map(|&fr| {
                e.set_frame(fr);
                e.graph.rehash(&e.sources);
                e.read_level(truth_node, LEVEL).2.iter().map(|p| p[3]).collect()
            })
            .collect();
        let (tw, th) = {
            let (w, h) = e.graph.size(rd, &e.sources);
            ((w >> LEVEL) as usize, (h >> LEVEL) as usize)
        };
        let file = out.join("mattes").join(format!("{name}.gcmatte"));
        if !file.is_file() {
            let mm = match &mut m {
                Some(mm) => mm,
                None => {
                    matte_helper::register()?;
                    m.insert(adam_matte::Model::load(model)?)
                }
            };
            let mut tr = adam_matte::Tracker::new(frames.len());
            for (i, &fr) in frames.iter().enumerate() {
                e.set_frame(fr);
                let (fw, fh) = e.graph.size(rd, &e.sources);
                let level = adam_engine::matte::read_level_for(fw, fh, adam_matte::image::MATTE_LONG as u32);
                let (w, h, px) = e.read_level(rd, level);
                let (w, h) = (w as usize, h as usize);
                let rgb: Vec<f32> = px.iter().flat_map(|c| [c[0], c[1], c[2]]).collect();
                let img = adam_matte::prepare(&px, w, h);
                let feats = mm.encode(&img)?;
                let o = if i == 0 {
                    let hard: Vec<bool> = truth[0].iter().map(|v| *v > 0.5).collect();
                    let Some((x, y)) = deepest(&hard, tw, th) else { anyhow::bail!("{name}: nothing selected on the first frame") };
                    let s = w as f32 / tw as f32;
                    let click = [[(x as f32 + 0.5) * s, (y as f32 + 0.5) * s, 1.0]];
                    // GEAR_COMP_EVAL_PICK: the artist picks, of the three candidates, the one closest
                    // to the truth (instead of the largest)
                    if std::env::var_os("GEAR_COMP_EVAL_PICK").is_some() {
                        let low = adam_matte::image::LOW;
                        let iou = |o: &adam_matte::Out| {
                            let (mut i, mut u) = (0, 0);
                            for (k, v) in o.low.iter().enumerate() {
                                let t = hard[(k / low * th / low) * tw + k % low * tw / low];
                                i += (*v > 0.0 && t) as u32;
                                u += (*v > 0.0 || t) as u32;
                            }
                            i as f32 / u.max(1) as f32
                        };
                        let mut best = (0.0, 1);
                        for k in 1..=3 {
                            let mut t = adam_matte::Tracker::new(frames.len());
                            t.pick = Some(k);
                            let j = iou(&t.click(mm, 0, &img, &feats, &click)?);
                            if j > best.0 {
                                best = (j, k);
                            }
                        }
                        eprintln!("{name}: candidate {} (J {:.3} at click)", best.1, best.0);
                        tr.pick = Some(best.1);
                        // GEAR_COMP_EVAL_ZOOM: the same click again on a full-resolution crop around
                        // the picked candidate (this many times its box), at the click only
                        if let Some(z) = std::env::var("GEAR_COMP_EVAL_ZOOM").ok().and_then(|v| v.parse::<f32>().ok()) {
                            let mut t = adam_matte::Tracker::new(1);
                            t.pick = Some(best.1);
                            let o = t.click(mm, 0, &img, &feats, &click)?;
                            let on: Vec<usize> = (0..low * low).filter(|&k| o.low[k] > 0.0).collect();
                            let (x0, x1) = (on.iter().map(|k| k % low).min().unwrap_or(0), on.iter().map(|k| k % low).max().unwrap_or(low - 1) + 1);
                            let (y0, y1) = (on.iter().map(|k| k / low).min().unwrap_or(0), on.iter().map(|k| k / low).max().unwrap_or(low - 1) + 1);
                            let (fw, fh, full) = e.read_level(rd, 0);
                            let (fw, fh) = (fw as usize, fh as usize);
                            // the box in full pixels, grown, at least a quarter of the long side
                            let (cx, cy) = ((x0 + x1) as f32 / 2.0 / low as f32 * fw as f32, (y0 + y1) as f32 / 2.0 / low as f32 * fh as f32);
                            let side = ((x1 - x0) as f32 / low as f32 * fw as f32).max((y1 - y0) as f32 / low as f32 * fh as f32) * z;
                            let side = side.max(fw.max(fh) as f32 / 8.0).min(fw.min(fh) as f32) as usize;
                            let (bx, by) = (((cx as usize).saturating_sub(side / 2)).min(fw - side), ((cy as usize).saturating_sub(side / 2)).min(fh - side));
                            let crop: Vec<[f32; 4]> = (0..side * side).map(|k| full[(by + k / side) * fw + bx + k % side]).collect();
                            let cimg = adam_matte::prepare(&crop, side, side);
                            let cf = mm.encode(&cimg)?;
                            let (px, py) = (click[0][0] / s * 2.0 - bx as f32, click[0][1] / s * 2.0 - by as f32);
                            let mut zb = (0.0, 0);
                            for k in 1..=3 {
                                let mut t = adam_matte::Tracker::new(1);
                                t.pick = Some(k);
                                let o = t.click(mm, 0, &cimg, &cf, &[[px, py, 1.0]])?;
                                // J at the truth's half size: outside the crop, nothing
                                let (mut i, mut u) = (0, 0);
                                for (q, &tv) in hard.iter().enumerate() {
                                    let (fx, fy) = ((q % tw) * 2, (q / tw) * 2);
                                    let m = fx >= bx && fx < bx + side && fy >= by && fy < by + side && o.low[((fy - by) * low / side) * low + (fx - bx) * low / side] > 0.0;
                                    i += (m && tv) as u32;
                                    u += (m || tv) as u32;
                                }
                                let j = i as f32 / u.max(1) as f32;
                                if j > zb.0 {
                                    zb = (j, k);
                                }
                            }
                            eprintln!("{name}: zoom x{z} crop {side}px of {fw}: candidate {} J {:.3} at click", zb.1, zb.0);
                        }
                    }
                    tr.click(mm, i as i32, &img, &feats, &click)?
                } else {
                    tr.follow(mm, i as i32, &feats, false)?
                };
                let matte = adam_matte::matte_from_logits(&o.low, &img);
                let (cw, ch, colours) = adam_matte::image::colour_maps(&rgb, &matte, img.mw, img.mh);
                let mixed = adam_matte::image::mix_map(&rgb, img.mw, img.mh, cw, ch, &colours);
                e.mattes.set(&file, fr, img.mw as u32, img.mh as u32, &matte, Some(&adam_engine::EdgeMaps { cw: cw as u32, ch: ch as u32, colours: &colours, mixed: &mixed }));
            }
            e.mattes.save(&file)?;
        }
        let mut out_line = format!("{name}:");
        for (k, &d) in details.iter().enumerate() {
            let ob = MatteObject { file: file.display().to_string(), edges: d, ..Default::default() };
            let mt = e.graph.add("Matte", NodeKind::Matte(Box::new(MatteParams { objects: vec![ob], output: 2, ..Default::default() })), vec![Some(rd)], [0.0, 100.0]);
            let mut js = Vec::new();
            for (i, &fr) in frames.iter().enumerate() {
                e.set_frame(fr);
                e.graph.rehash(&e.sources);
                let alpha: Vec<f32> = e.read_level(mt, LEVEL).2.iter().map(|p| p[3]).collect();
                if std::env::var("GEAR_COMP_EVAL_DUMP").ok().and_then(|v| v.parse::<usize>().ok()) == Some(i) {
                    for (tag, v) in [("matte", &alpha), ("truth", &truth[i])] {
                        let g: Vec<u8> = v.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0) as u8).collect();
                        image::GrayImage::from_raw(tw as u32, th as u32, g).unwrap().save(out.join(format!("{name}_{i}_{tag}_edges{d}.png")))?;
                    }
                }
                js.push(soft_j(&alpha, &truth[i]));
            }
            e.graph.remove(mt);
            let mean = js.iter().sum::<f32>() / js.len().max(1) as f32;
            out_line += &format!(" edges {d}: {mean:.3} (worst {:.3})", js.iter().copied().fold(1.0, f32::min));
            all[k].push(mean);
        }
        println!("{out_line}");
        e.graph.remove(truth_node);
        e.graph.remove(rd);
    }
    if !all[0].is_empty() {
        println!("\n== {} shots", all[0].len());
        for (k, d) in details.iter().enumerate() {
            println!("edge detail {d}: mean J {:.3}", all[k].iter().sum::<f32>() / all[k].len() as f32);
        }
    }
    Ok(())
}
