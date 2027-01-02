//! matte_bench: the Matte model on DAVIS 2017 (shots with their objects' true masks), as an
//! artist would use it: one click on the first frame, the shot followed, then corrections where
//! it is worst (a click at the heart of the largest error, as in the interactive benchmarks).
//! Per round: J (overlap with the truth), F (edges within 0.8 % of the diagonal), and on the
//! first round the edges' flicker (dtSSD) and whether the model's own confidence finds the bad
//! frames. Writes a CSV per frame and prints a summary.
//! usage: matte_bench <model dir> <DAVIS dir> <out dir> [shots, comma separated | val] [rounds]
//!        [fwd | blend | conf: how corrections reach the other frames]
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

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

/// Chamfer (3-4) distance, in pixels, from each pixel to the nearest `true` one.
fn distance(m: &[bool], w: usize, h: usize) -> Vec<f32> {
    let big = 1e9f32;
    let mut d: Vec<f32> = m.iter().map(|&b| if b { 0.0 } else { big }).collect();
    let (a, b) = (1.0f32, 1.4f32);
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let mut v = d[i];
            if x > 0 {
                v = v.min(d[i - 1] + a);
            }
            if y > 0 {
                v = v.min(d[i - w] + a);
                if x > 0 {
                    v = v.min(d[i - w - 1] + b);
                }
                if x + 1 < w {
                    v = v.min(d[i - w + 1] + b);
                }
            }
            d[i] = v;
        }
    }
    for y in (0..h).rev() {
        for x in (0..w).rev() {
            let i = y * w + x;
            let mut v = d[i];
            if x + 1 < w {
                v = v.min(d[i + 1] + a);
            }
            if y + 1 < h {
                v = v.min(d[i + w] + a);
                if x + 1 < w {
                    v = v.min(d[i + w + 1] + b);
                }
                if x > 0 {
                    v = v.min(d[i + w - 1] + b);
                }
            }
            d[i] = v;
        }
    }
    d
}

fn boundary(m: &[bool], w: usize, h: usize) -> Vec<bool> {
    (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            m[i] && ((x > 0 && !m[i - 1]) || (x + 1 < w && !m[i + 1]) || (y > 0 && !m[i - w]) || (y + 1 < h && !m[i + w]))
        })
        .collect()
}

/// J: intersection over union (1 when both are empty).
fn jaccard(p: &[bool], g: &[bool]) -> f32 {
    let i = p.iter().zip(g).filter(|(a, b)| **a && **b).count();
    let u = p.iter().zip(g).filter(|(a, b)| **a || **b).count();
    if u == 0 {
        1.0
    } else {
        i as f32 / u as f32
    }
}

/// F: edge precision and recall within `tol` pixels.
fn fmeasure(p: &[bool], g: &[bool], w: usize, h: usize, tol: f32) -> f32 {
    let (bp, bg) = (boundary(p, w, h), boundary(g, w, h));
    let (np, ng) = (bp.iter().filter(|b| **b).count(), bg.iter().filter(|b| **b).count());
    if np == 0 && ng == 0 {
        return 1.0;
    }
    if np == 0 || ng == 0 {
        return 0.0;
    }
    let (dp, dg) = (distance(&bp, w, h), distance(&bg, w, h));
    let prec = bp.iter().zip(&dg).filter(|(b, d)| **b && **d <= tol).count() as f32 / np as f32;
    let rec = bg.iter().zip(&dp).filter(|(b, d)| **b && **d <= tol).count() as f32 / ng as f32;
    if prec + rec == 0.0 {
        0.0
    } else {
        2.0 * prec * rec / (prec + rec)
    }
}

/// The point deepest inside `m` (farthest from its edge and the frame's), or None when empty.
fn deepest(m: &[bool], w: usize, h: usize) -> Option<(usize, f32)> {
    let mut out: Vec<bool> = m.iter().map(|b| !b).collect();
    for x in 0..w {
        out[x] = true;
        out[(h - 1) * w + x] = true;
    }
    for y in 0..h {
        out[y * w] = true;
        out[y * w + w - 1] = true;
    }
    let d = distance(&out, w, h);
    (0..w * h).filter(|&i| m[i]).max_by(|&a, &b| d[a].total_cmp(&d[b])).map(|i| (i, d[i]))
}

/// Spearman rank correlation.
fn spearman(a: &[f32], b: &[f32]) -> f32 {
    let rank = |v: &[f32]| {
        let mut idx: Vec<usize> = (0..v.len()).collect();
        idx.sort_by(|&i, &j| v[i].total_cmp(&v[j]));
        let mut r = vec![0f32; v.len()];
        for (k, &i) in idx.iter().enumerate() {
            r[i] = k as f32;
        }
        r
    };
    let (ra, rb) = (rank(a), rank(b));
    let n = a.len() as f32;
    let (ma, mb) = (ra.iter().sum::<f32>() / n, rb.iter().sum::<f32>() / n);
    let cov: f32 = ra.iter().zip(&rb).map(|(x, y)| (x - ma) * (y - mb)).sum();
    let va: f32 = ra.iter().map(|x| (x - ma).powi(2)).sum();
    let vb: f32 = rb.iter().map(|y| (y - mb).powi(2)).sum();
    cov / (va * vb).sqrt().max(1e-9)
}

struct Frame {
    img: adam_matte::Prepared,
    feats: adam_matte::Feats,
    /// Object ids per pixel.
    ids: Vec<u8>,
}

/// One frame's answer: the matte and the model's confidence.
struct Answer {
    matte: Vec<f32>,
    iou: f32,
    score: f32,
}

/// How a correction reaches the other frames.
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    /// Forward only (as the Matte node today).
    Fwd,
    /// Also followed backwards from each key to the one before; the two cross-faded by
    /// distance to each key.
    Blend,
    /// Same, keeping per frame the answer the model is surest of.
    Conf,
}

/// The whole shot for the keys so far: followed forward from the first frame, each key
/// followed then clicked (as an artist corrects a frame already computed).
fn run(m: &mut adam_matte::Model, frames: &[Frame], keys: &std::collections::BTreeMap<usize, Vec<[f32; 3]>>, mode: Mode, step: &mut Duration) -> anyhow::Result<Vec<Answer>> {
    let mut tr = adam_matte::Tracker::new(frames.len());
    let mut out = Vec::with_capacity(frames.len());
    for (i, f) in frames.iter().enumerate() {
        let t = Instant::now();
        let o = match keys.get(&i) {
            Some(pts) if i == 0 => tr.click(m, 0, &f.img, &f.feats, pts)?,
            Some(pts) => {
                tr.follow(m, i as i32, &f.feats, false)?;
                tr.click(m, i as i32, &f.img, &f.feats, pts)?
            }
            None => tr.follow(m, i as i32, &f.feats, false)?,
        };
        *step += t.elapsed();
        out.push(Answer { matte: adam_matte::matte_from_logits(&o.low, &f.img), iou: o.iou, score: o.score });
    }
    let last = keys.keys().next_back().copied().unwrap_or(0);
    if mode == Mode::Fwd || last == 0 {
        return Ok(out);
    }
    // backwards from the last key, with every key's memory
    for i in (0..last).rev() {
        if keys.contains_key(&i) {
            continue;
        }
        let f = &frames[i];
        let t = Instant::now();
        let o = tr.follow(m, i as i32, &f.feats, true)?;
        *step += t.elapsed();
        let k1 = keys.range(..i).next_back().map(|(k, _)| *k).unwrap_or(0);
        let k2 = keys.range(i..).next().map(|(k, _)| *k).unwrap_or(last);
        let w = (i - k1) as f32 / (k2 - k1).max(1) as f32;
        let back = adam_matte::matte_from_logits(&o.low, &f.img);
        let a = &mut out[i];
        match mode {
            Mode::Blend => {
                for (v, b) in a.matte.iter_mut().zip(&back) {
                    *v = *v * (1.0 - w) + b * w;
                }
                a.iou = a.iou * (1.0 - w) + o.iou * w;
            }
            Mode::Conf => {
                if o.iou > a.iou {
                    *a = Answer { matte: back, iou: o.iou, score: o.score };
                }
            }
            Mode::Fwd => {}
        }
    }
    Ok(out)
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let (model, davis, out_dir) = (Path::new(&a[1]), PathBuf::from(&a[2]), PathBuf::from(&a[3]));
    let rounds: usize = a.get(5).map(|s| s.parse()).transpose()?.unwrap_or(5);
    let mode = match a.get(6).map(String::as_str) {
        Some("blend") => Mode::Blend,
        Some("conf") => Mode::Conf,
        _ => Mode::Fwd,
    };
    let shots: Vec<String> = match a.get(4).map(String::as_str) {
        None | Some("val") => std::fs::read_to_string(davis.join("ImageSets/2017/val.txt"))?.lines().map(str::to_owned).filter(|s| !s.is_empty()).collect(),
        Some(s) => s.split(',').map(str::to_owned).collect(),
    };
    std::fs::create_dir_all(&out_dir)?;
    let mut m = adam_matte::Model::load(model)?;
    m.warm()?;
    let mut csv = String::from("shot,object,round,frame,J,F,iou_pred,score,dtssd\n");
    // per round: J&F of every object; first round: (predicted, true J) of every frame
    let mut jf: Vec<Vec<f32>> = vec![Vec::new(); rounds];
    let (mut conf, mut truth, mut flicker) = (Vec::new(), Vec::new(), Vec::new());
    let mut looked: Vec<usize> = Vec::new();
    let mut clicks_to_90 = Vec::new();
    let (mut enc, mut encoded, mut step, mut steps) = (Duration::ZERO, 0usize, Duration::ZERO, 0usize);
    for shot in &shots {
        let jd = davis.join("JPEGImages/480p").join(shot);
        let ad = davis.join("Annotations/480p").join(shot);
        let mut names: Vec<PathBuf> = std::fs::read_dir(&jd)?.filter_map(|e| e.ok()).map(|e| e.path()).collect();
        names.sort();
        let mut frames = Vec::new();
        for p in &names {
            let im = image::open(p)?.to_rgb8();
            let (w, h) = (im.width() as usize, im.height() as usize);
            let img = adam_matte::prepare_display(im.as_raw().iter().map(|&v| v as f32 / 255.0).collect(), w, h);
            let t = Instant::now();
            let feats = m.encode(&img)?;
            enc += t.elapsed();
            encoded += 1;
            let an = image::open(ad.join(p.file_stem().unwrap()).with_extension("png"))?.to_rgb8();
            let ids = an.pixels().map(|px| (0..=20u8).find(|&id| voc(id) == px.0).unwrap_or(0)).collect();
            frames.push(Frame { img, feats, ids });
        }
        let (w, h) = (frames[0].img.w, frames[0].img.h);
        let tol = (0.008 * ((w * w + h * h) as f32).sqrt()).round();
        let mut objects: Vec<u8> = frames[0].ids.iter().copied().filter(|&i| i > 0).collect();
        objects.sort();
        objects.dedup();
        for &obj in &objects {
            let gt: Vec<Vec<bool>> = frames.iter().map(|f| f.ids.iter().map(|&i| i == obj).collect()).collect();
            let mut keys = std::collections::BTreeMap::new();
            let Some((c, _)) = deepest(&gt[0], w, h) else { continue };
            keys.insert(0usize, vec![[(c % w) as f32 + 0.5, (c / w) as f32 + 0.5, 1.0]]);
            let mut reached = None;
            for round in 0..rounds {
                let ans = run(&mut m, &frames, &keys, mode, &mut step)?;
                steps += frames.len();
                let pred: Vec<Vec<bool>> = ans.iter().map(|a| a.matte.iter().map(|&v| v > 0.5).collect()).collect();
                let js: Vec<f32> = pred.iter().zip(&gt).map(|(p, g)| jaccard(p, g)).collect();
                let fs: Vec<f32> = pred.iter().zip(&gt).map(|(p, g)| fmeasure(p, g, w, h, tol)).collect();
                // first and last frames aside, as DAVIS does
                let inner = 1..frames.len().saturating_sub(1).max(2);
                let mean = |v: &[f32]| v[inner.clone()].iter().sum::<f32>() / inner.len() as f32;
                let score = 0.5 * (mean(&js) + mean(&fs));
                jf[round].push(score);
                if reached.is_none() && score >= 0.9 {
                    reached = Some(round + 1);
                }
                for i in 0..frames.len() {
                    let dt = if i == 0 {
                        0.0
                    } else {
                        let n = ans[i].matte.len() as f32;
                        let s: f32 = (0..ans[i].matte.len())
                            .map(|k| {
                                let dp = ans[i].matte[k] - ans[i - 1].matte[k];
                                let dg = gt[i][k] as u8 as f32 - gt[i - 1][k] as u8 as f32;
                                (dp - dg).powi(2)
                            })
                            .sum();
                        (s / n).sqrt() * 100.0
                    };
                    if round == 0 {
                        if i > 0 {
                            conf.push(ans[i].iou);
                            truth.push(js[i]);
                            flicker.push(dt);
                        }
                    }
                    csv += &format!("{shot},{obj},{},{i},{:.4},{:.4},{:.4},{:.3},{:.4}\n", round + 1, js[i], fs[i], ans[i].iou, ans[i].score, dt);
                }
                println!("{shot} #{obj} round {}: J&F {:.3} (worst frame J {:.3})", round + 1, score, js.iter().copied().fold(1.0, f32::min));
                if round + 1 == rounds {
                    break;
                }
                // the correction: the worst frame, a click at the heart of its largest error;
                // GEAR_COMP_BENCH_PICK=doubt: the artist goes through the frames from the least confident
                // (the doubt timeline) and corrects the first one truly wrong (J < 0.8); scan: from
                // the first frame on, as without the timeline
                let pick = std::env::var("GEAR_COMP_BENCH_PICK").unwrap_or_default();
                // first: the doubtful frames (as the timeline marks them) from the first on, then
                // the others; `looked`: the frames the artist looks at before the one corrected
                let worst = if pick == "doubt" || pick == "scan" || pick == "first" {
                    let c = |i: usize| if ans[i].score > 0.0 { ans[i].iou } else { -1.0 };
                    let mut order: Vec<usize> = (0..frames.len()).collect();
                    if pick == "doubt" {
                        order.sort_by(|&x, &y| c(x).total_cmp(&c(y)));
                    } else if pick == "first" {
                        order.sort_by_key(|&i| (c(i) >= 0.85, i));
                    }
                    let k = order.iter().position(|&i| js[i] < 0.8);
                    looked.push(k.map_or(frames.len(), |k| k + 1));
                    k.map(|k| order[k])
                } else {
                    (0..frames.len()).min_by(|&x, &y| js[x].total_cmp(&js[y]))
                };
                // nothing wrong left: the next rounds keep this score (counted, as with clicks)
                let Some(worst) = worst else { continue };
                let fneg: Vec<bool> = gt[worst].iter().zip(&pred[worst]).map(|(g, p)| *g && !p).collect();
                let fpos: Vec<bool> = gt[worst].iter().zip(&pred[worst]).map(|(g, p)| !g && *p).collect();
                let cand = [(deepest(&fneg, w, h), 1.0), (deepest(&fpos, w, h), 0.0)];
                let Some(((c, _), label)) = cand.iter().filter_map(|(d, l)| d.map(|d| (d, *l))).max_by(|x, y| x.0 .1.total_cmp(&y.0 .1)) else { break };
                keys.entry(worst).or_insert_with(Vec::new).push([(c % w) as f32 + 0.5, (c / w) as f32 + 0.5, label]);
            }
            clicks_to_90.push(reached);
        }
    }
    std::fs::write(out_dir.join("frames.csv"), csv)?;
    if !looked.is_empty() {
        println!("frames looked at per correction: {:.1}", looked.iter().sum::<usize>() as f32 / looked.len() as f32);
    }

    println!("\n== {} shots, {} objects", shots.len(), jf[0].len());
    for (r, v) in jf.iter().enumerate() {
        println!("clicks {}: J&F {:.3}", r + 1, v.iter().sum::<f32>() / v.len().max(1) as f32);
    }
    let ok = clicks_to_90.iter().filter(|c| c.is_some()).count();
    let mean_clicks = clicks_to_90.iter().map(|c| c.unwrap_or(rounds + 1) as f32).sum::<f32>() / clicks_to_90.len().max(1) as f32;
    println!("J&F >= 0.9 reached for {ok}/{} objects; clicks (failures counted {}): {mean_clicks:.2}", clicks_to_90.len(), rounds + 1);
    println!("flicker dtSSD (one click): {:.3}", flicker.iter().sum::<f32>() / flicker.len().max(1) as f32);
    // does the model's confidence point at the bad frames?
    let bad = truth.iter().filter(|j| **j < 0.8).count();
    let mut idx: Vec<usize> = (0..conf.len()).collect();
    idx.sort_by(|&x, &y| conf[x].total_cmp(&conf[y]));
    let low = &idx[..(idx.len() / 10).max(1)];
    let caught = low.iter().filter(|&&i| truth[i] < 0.8).count();
    println!(
        "confidence vs true J: Spearman {:.3}; bad frames (J < 0.8) {bad}/{} = {:.1} %; among the 10 % least confident: {:.1} % bad, {:.1} % of all bad frames",
        spearman(&conf, &truth),
        truth.len(),
        100.0 * bad as f32 / truth.len().max(1) as f32,
        100.0 * caught as f32 / low.len() as f32,
        100.0 * caught as f32 / bad.max(1) as f32
    );
    println!("speed: encode {:.1} ms/frame, follow {:.1} ms/frame", enc.as_secs_f64() * 1e3 / encoded.max(1) as f64, step.as_secs_f64() * 1e3 / steps.max(1) as f64);
    Ok(())
}
