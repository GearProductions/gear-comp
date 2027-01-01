//! High-quality subjects: objects of an Auto Cryptomatte whose edges were drawn again by another
//! matting model (an add-on's, guided by the object's own matte), put back into the
//! Cryptomatte's ranks.
//!
//! The analysis says *which* object a pixel belongs to; the subject's new matte says *how much*.
//! Per pixel: each subject takes its new matte (several subjects claiming more than the whole
//! pixel share it in proportion to their mattes), the other objects share what is left in
//! proportion to what they had. Where nobody else had anything (inside the subject's old
//! matte, which the new one opens: gaps between strands), the nearest other object takes it;
//! where the subject had nothing (a shoulder or strands the analysis missed), the subject's
//! nearest part takes its new matte. Everything is decided from the mattes, never from names.

use crate::crypto::RANKS;
use rayon::prelude::*;
use std::collections::HashMap;

/// Below this, a coverage counts as none.
const EPS: f32 = 1e-4;
/// A subject's new matte below this is taken as none (8-bit black).
const FLOOR: f32 = 1.0 / 255.0;
/// Where subjects claim more than the whole pixel, each one's claim counts as its new matte ×
/// (what the analysis gave it + this): the analysis' owner wins, a pixel nobody had is shared.
const CLAIM: f32 = 0.05;
/// An object the analysis gave pixels to, whose share a subject's new matte takes (where the
/// subject had nothing) above this, is kept as the analysis made it there: the matte veils it
/// (a bike in front of its rider, 7 % of it under a faint veil), it does not draw the subject's
/// strands over it (the wall behind them, 0.1 %; the ground, 0.3 %).
const PROTECT: f64 = 0.02;

/// A name without its leading slash (`/person_1/hair` and `person_1/hair` are the same object).
fn bare(n: &str) -> &str {
    n.trim_start_matches('/')
}

/// The top-level objects of a manifest (`/tree_1/leaves` → `/tree_1`), each once, sorted, the
/// background left out.
pub fn top_level(manifest: &[(String, u32)]) -> Vec<String> {
    let mut out: Vec<String> = manifest
        .iter()
        .map(|(n, _)| bare(n).split('/').next().unwrap_or_default().to_string())
        .filter(|n| !n.is_empty() && n != crate::crypto::BACKGROUND)
        .map(|n| format!("/{n}"))
        .collect();
    out.sort();
    out.dedup();
    out
}

/// The IDs of a subject: the object named `subject` and its parts (`/person_1` and
/// `/person_1/hair`).
pub fn ids_of(manifest: &[(String, u32)], subject: &str) -> Vec<u32> {
    let s = bare(subject);
    manifest
        .iter()
        .filter(|(n, _)| {
            let n = bare(n);
            n == s || n.strip_prefix(s).is_some_and(|rest| rest.starts_with('/'))
        })
        .map(|(_, id)| *id)
        .collect()
}

/// How much of each pixel the objects `ids` cover (every rank).
pub fn coverage(planes: &[Vec<f32>], ids: &[u32]) -> Vec<f32> {
    let n = planes.first().map_or(0, Vec::len);
    (0..n)
        .into_par_iter()
        .map(|i| {
            (0..RANKS.min(planes.len() / 2))
                .filter(|r| planes[2 * r + 1][i] > 0.0 && ids.contains(&planes[2 * r][i].to_bits()))
                .map(|r| planes[2 * r + 1][i])
                .sum()
        })
        .collect()
}

/// Labels (0: none) spread into the pixels that have none, each taking a near one: a pyramid
/// where a cell takes the first label of the four below it, then down again, where a cell with
/// none takes its parent's. Everything stays 0 when no pixel has a label.
fn fill_labels(lab: Vec<u32>, w: usize, h: usize) -> Vec<u32> {
    let mut levels = vec![(w, h, lab)];
    loop {
        let (lw, lh, l) = levels.last().expect("one");
        if (*lw <= 1 && *lh <= 1) || !l.contains(&0) {
            break;
        }
        let (nw, nh) = (lw.div_ceil(2), lh.div_ceil(2));
        let next: Vec<u32> = (0..nw * nh)
            .into_par_iter()
            .map(|i| {
                let (x, y) = (2 * (i % nw), 2 * (i / nw));
                [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)]
                    .into_iter()
                    .filter(|&(xx, yy)| xx < *lw && yy < *lh)
                    .map(|(xx, yy)| l[yy * lw + xx])
                    .find(|&v| v != 0)
                    .unwrap_or(0)
            })
            .collect();
        levels.push((nw, nh, next));
    }
    while levels.len() > 1 {
        let (pw, _, parent) = levels.pop().expect("two");
        let (lw, _, l) = levels.last_mut().expect("one");
        let lw = *lw;
        l.par_iter_mut().enumerate().filter(|(_, v)| **v == 0).for_each(|(i, v)| *v = parent[(i / lw / 2) * pw + (i % lw) / 2]);
    }
    levels.pop().expect("one").2
}

/// Per pixel, the strongest of the objects that `keep` accepts (0: none of them there), then
/// spread where there is none (`fill_labels`).
fn nearest(planes: &[Vec<f32>], w: usize, h: usize, keep: impl Fn(u32) -> bool + Sync) -> Vec<u32> {
    let lab: Vec<u32> = (0..w * h)
        .into_par_iter()
        .map(|i| {
            let mut best = (0u32, 0f32);
            for r in 0..RANKS {
                let (id, c) = (planes[2 * r][i].to_bits(), planes[2 * r + 1][i]);
                if c > best.1 && keep(id) {
                    best = (id, c);
                }
            }
            best.0
        })
        .collect();
    fill_labels(lab, w, h)
}

/// The objects each subject's new matte veils (`PROTECT`): per subject (its index among the kept
/// ones), the IDs of the other objects whose share it takes, where it had nothing, above `PROTECT`.
/// `rest`: what the analysis gave to no object (its `BACKGROUND`), never kept: a shoulder the
/// analysis missed is there.
fn veiled(planes: &[Vec<f32>], w: usize, h: usize, subjects: &[&(Vec<u32>, Vec<f32>)], of: &HashMap<u32, usize>, rest: Option<u32>) -> Vec<Vec<u32>> {
    let n = subjects.len();
    // per object not a subject: its area, and how much each subject's matte takes of it
    let (area, taken) = (0..h)
        .into_par_iter()
        .fold(
            || (HashMap::<u32, f64>::new(), vec![HashMap::<u32, f64>::new(); n]),
            |(mut area, mut taken), y| {
                let mut old = vec![0f32; n];
                for x in 0..w {
                    let i = y * w + x;
                    old.iter_mut().for_each(|v| *v = 0.0);
                    for r in 0..RANKS {
                        let (id, c) = (planes[2 * r][i].to_bits(), planes[2 * r + 1][i]);
                        if c > 0.0 {
                            if let Some(&k) = of.get(&id) {
                                old[k] += c;
                            }
                        }
                    }
                    for r in 0..RANKS {
                        let (id, c) = (planes[2 * r][i].to_bits(), planes[2 * r + 1][i]);
                        if c <= 0.0 || of.contains_key(&id) || Some(id) == rest {
                            continue;
                        }
                        *area.entry(id).or_default() += c as f64;
                        for k in 0..n {
                            let v = subjects[k].1[i].clamp(0.0, 1.0);
                            if old[k] <= EPS && v >= FLOOR {
                                *taken[k].entry(id).or_default() += (v * c) as f64;
                            }
                        }
                    }
                }
                (area, taken)
            },
        )
        .reduce(
            || (HashMap::new(), vec![HashMap::new(); n]),
            |(mut a, mut t), (b, u)| {
                for (id, v) in b {
                    *a.entry(id).or_default() += v;
                }
                for (tk, uk) in t.iter_mut().zip(u) {
                    for (id, v) in uk {
                        *tk.entry(id).or_default() += v;
                    }
                }
                (a, t)
            },
        );
    taken
        .into_iter()
        .map(|t| {
            let mut ids: Vec<u32> =
                t.into_iter().filter(|(id, v)| area.get(id).is_some_and(|a| *a > 0.0 && v / a > PROTECT)).map(|(id, _)| id).collect();
            ids.sort_unstable();
            ids
        })
        .collect()
}

/// Puts the subjects' new mattes into a Cryptomatte's ranks (`planes`: per rank, its ID as float
/// bits and its coverage, w × h each, as `crypto::Analysis::ranks` makes them). `subjects`: per
/// subject, its IDs (`ids_of`) and its new matte (w × h, 0..1). A subject without IDs is left out.
/// `rest`: the ID of what the analysis gave to no object (its `BACKGROUND`), if any.
/// Returns, per subject given, the other objects it veils and that were kept as the analysis
/// made them (`PROTECT`): ticked as subjects too, their own edges are drawn.
pub fn replace(planes: &mut [Vec<f32>], w: usize, h: usize, subjects: &[(Vec<u32>, Vec<f32>)], rest: Option<u32>) -> Vec<Vec<u32>> {
    let mut out = vec![Vec::new(); subjects.len()];
    let given: Vec<usize> = (0..subjects.len()).filter(|&k| !subjects[k].0.is_empty() && subjects[k].1.len() == w * h).collect();
    let subjects: Vec<&(Vec<u32>, Vec<f32>)> = given.iter().map(|&k| &subjects[k]).collect();
    if subjects.is_empty() || planes.len() < 2 * RANKS || planes.iter().any(|p| p.len() != w * h) {
        return out;
    }
    let of: HashMap<u32, usize> = subjects.iter().enumerate().flat_map(|(k, (ids, _))| ids.iter().map(move |&i| (i, k))).collect();
    let veils = veiled(planes, w, h, &subjects, &of, rest);
    for (k, v) in veils.iter().enumerate() {
        out[given[k]] = v.clone();
    }
    // where a subject (or the others) had nothing, the nearest of its parts (of them) takes it
    let near_subject: Vec<Option<Vec<u32>>> =
        subjects.iter().map(|(ids, _)| (ids.len() > 1).then(|| nearest(planes, w, h, |id| ids.contains(&id)))).collect();
    let near_other = nearest(planes, w, h, |id| id != 0 && !of.contains_key(&id));
    let mut rows: Vec<Vec<&mut [f32]>> = (0..h).map(|_| Vec::with_capacity(2 * RANKS)).collect();
    for p in planes.iter_mut().take(2 * RANKS) {
        for (y, r) in p.chunks_mut(w).enumerate() {
            rows[y].push(r);
        }
    }
    let n = subjects.len();
    rows.into_par_iter().enumerate().for_each(|(y, mut row)| {
        let mut new = vec![0f32; n];
        let mut old = vec![0f32; n];
        let mut cell: Vec<(u32, f32)> = Vec::with_capacity(2 * RANKS + n + 1);
        for x in 0..w {
            let i = y * w + x;
            old.iter_mut().for_each(|v| *v = 0.0);
            let mut others = 0.0;
            for r in 0..RANKS {
                let (id, c) = (row[2 * r][x].to_bits(), row[2 * r + 1][x]);
                if c <= 0.0 {
                    continue;
                }
                match of.get(&id) {
                    Some(&k) => old[k] += c,
                    None => others += c,
                }
            }
            // the subjects' new mattes, not over the objects they veil where they had nothing;
            // a pixel they claim more than once goes mostly to the one the analysis had there (a
            // bike's matte reaching over the rider's legs)
            for (k, (_, m)) in subjects.iter().enumerate() {
                let v = m[i].clamp(0.0, 1.0);
                let mut v = if v < FLOOR { 0.0 } else { v };
                if v > 0.0 && old[k] <= EPS && !veils[k].is_empty() {
                    let kept: f32 = (0..RANKS)
                        .filter(|&r| row[2 * r + 1][x] > 0.0 && veils[k].binary_search(&row[2 * r][x].to_bits()).is_ok())
                        .map(|r| row[2 * r + 1][x])
                        .sum();
                    v *= (1.0 - kept).clamp(0.0, 1.0);
                }
                new[k] = v;
            }
            let sum: f32 = new.iter().sum();
            if sum > 1.0 {
                let weight: f32 = new.iter().zip(&old).map(|(v, o)| v * (o + CLAIM)).sum();
                if weight > 0.0 {
                    for (v, o) in new.iter_mut().zip(&old) {
                        *v = *v * (o + CLAIM) / weight;
                    }
                }
            }
            let rest = (1.0 - new.iter().sum::<f32>()).max(0.0);
            cell.clear();
            for r in 0..RANKS {
                let (id, c) = (row[2 * r][x].to_bits(), row[2 * r + 1][x]);
                if c <= 0.0 {
                    continue;
                }
                match of.get(&id) {
                    Some(&k) if old[k] > EPS => cell.push((id, c * new[k] / old[k])),
                    Some(_) => {}
                    None if others > EPS => cell.push((id, c * rest / others)),
                    None => {}
                }
            }
            for k in 0..n {
                if old[k] <= EPS && new[k] > 0.0 {
                    let id = match &near_subject[k] {
                        Some(m) => m[i],
                        None => subjects[k].0[0],
                    };
                    if id != 0 {
                        cell.push((id, new[k]));
                    }
                }
            }
            if others <= EPS && rest > EPS && near_other[i] != 0 {
                cell.push((near_other[i], rest));
            }
            cell.retain(|(_, c)| *c > 0.0);
            cell.sort_by(|a, b| b.1.total_cmp(&a.1));
            for r in 0..RANKS {
                let (id, c) = cell.get(r).copied().unwrap_or((0, 0.0));
                row[2 * r][x] = if c > 0.0 { f32::from_bits(id) } else { 0.0 };
                row[2 * r + 1][x] = c;
            }
        }
    });
    out
}

/// A matte resized to (w, h), bilinear, pixel centres aligned.
pub fn resize(m: &[f32], mw: usize, mh: usize, w: usize, h: usize) -> Vec<f32> {
    if (mw, mh) == (w, h) {
        return m.to_vec();
    }
    if mw == 0 || mh == 0 {
        return vec![0.0; w * h];
    }
    let axis = |o: usize, src: usize| -> Vec<(usize, usize, f32)> {
        (0..o)
            .map(|i| {
                let x = ((i as f32 + 0.5) * src as f32 / o as f32 - 0.5).clamp(0.0, (src - 1) as f32);
                let x0 = x.floor() as usize;
                (x0, (x0 + 1).min(src - 1), x - x0 as f32)
            })
            .collect()
    };
    let (ax, ay) = (axis(w, mw), axis(h, mh));
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            let ((x0, x1, fx), (y0, y1, fy)) = (ax[i % w], ay[i / w]);
            let at = |xx: usize, yy: usize| m[yy * mw + xx];
            (at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx) * (1.0 - fy) + (at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx) * fy
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const PERSON: u32 = 0x4100_0001;
    const HAIR: u32 = 0x4100_0002;
    const WALL: u32 = 0x4200_0001;
    const BIKE: u32 = 0x4300_0001;

    /// Ranks of a w × h image from each pixel's (id, coverage) list.
    fn planes(px: &[Vec<(u32, f32)>]) -> Vec<Vec<f32>> {
        let mut p: Vec<Vec<f32>> = (0..2 * RANKS).map(|_| vec![0.0; px.len()]).collect();
        for (i, cell) in px.iter().enumerate() {
            for (r, (id, c)) in cell.iter().enumerate() {
                p[2 * r][i] = f32::from_bits(*id);
                p[2 * r + 1][i] = *c;
            }
        }
        p
    }

    fn cov(p: &[Vec<f32>], i: usize, id: u32) -> f32 {
        coverage(p, &[id])[i]
    }

    #[test]
    fn names_group_by_top_level_object() {
        let m: Vec<(String, u32)> = vec![
            ("/person_1".into(), PERSON),
            ("/person_1/hair".into(), HAIR),
            ("/person_10".into(), 7),
            ("/wall_1".into(), WALL),
            ("background".into(), 9),
        ];
        assert_eq!(top_level(&m), vec!["/person_1", "/person_10", "/wall_1"]);
        assert_eq!(ids_of(&m, "/person_1"), vec![PERSON, HAIR]);
        assert_eq!(ids_of(&m, "person_10"), vec![7]);
    }

    #[test]
    fn the_subject_takes_its_new_matte_and_the_others_share_the_rest() {
        // the subject's edge, a pixel it lacked, its core, the wall alone; then wall and bike far
        // from it (objects of a real size: the subject takes a small share of them)
        let mut px = vec![vec![(PERSON, 0.9), (WALL, 0.1)], vec![(WALL, 0.6), (BIKE, 0.4)], vec![(PERSON, 1.0)], vec![(WALL, 1.0)]];
        px.extend((0..200).map(|i| vec![(if i < 100 { WALL } else { BIKE }, 1.0)]));
        let w = px.len();
        let mut p = planes(&px);
        let mut new = vec![0.0; w];
        new[..3].copy_from_slice(&[0.5, 0.6, 0.7]);
        assert_eq!(replace(&mut p, w, 1, &[(vec![PERSON], new)], None), vec![Vec::<u32>::new()]);
        let near = |a: f32, b: f32| (a - b).abs() < 1e-5;
        // edge: the subject 0.5, the wall the rest
        assert!(near(cov(&p, 0, PERSON), 0.5) && near(cov(&p, 0, WALL), 0.5));
        // strands the analysis missed: the subject 0.6, the others share 0.4 as they had it
        assert!(near(cov(&p, 1, PERSON), 0.6) && near(cov(&p, 1, WALL), 0.24) && near(cov(&p, 1, BIKE), 0.16));
        // its core opened: the nearest other object (the wall, as near as the bike's pixel is) takes the rest
        assert!(near(cov(&p, 2, PERSON), 0.7));
        assert!(near(cov(&p, 2, WALL) + cov(&p, 2, BIKE), 0.3));
        // untouched where the subject is nowhere
        assert!(near(cov(&p, 3, WALL), 1.0) && near(cov(&p, 3, PERSON), 0.0));
    }

    #[test]
    fn two_subjects_share_a_pixel_both_claim_and_parts_keep_their_share() {
        let mut p = planes(&[vec![(PERSON, 0.5), (HAIR, 0.3), (BIKE, 0.2)], vec![(HAIR, 1.0)], vec![(BIKE, 1.0)]]);
        replace(&mut p, 3, 1, &[(vec![PERSON, HAIR], vec![0.8, 1.0, 0.6]), (vec![BIKE], vec![0.8, 0.0, 0.0])], None);
        let near = |a: f32, b: f32| (a - b).abs() < 1e-5;
        // 0.8 + 0.8 claimed: the person had 0.8 of it, the bike 0.2 (weights 0.85 and 0.25);
        // the person's parts keep their 5 : 3
        assert!(near(cov(&p, 0, PERSON) + cov(&p, 0, HAIR), 0.85 / 1.1) && near(cov(&p, 0, BIKE), 0.25 / 1.1));
        assert!(near(cov(&p, 0, PERSON) / cov(&p, 0, HAIR), 5.0 / 3.0));
        // where the person had nothing, a near part of it takes its new matte
        assert!(near(cov(&p, 2, HAIR) + cov(&p, 2, PERSON), 0.6));
        // the bike lost the pixel and no other object is near: the rest stays uncovered
        assert!(near(cov(&p, 2, BIKE), 0.0));
    }

    /// A subject's faint veil over much of a small object in front of it is not taken: the object
    /// keeps the analysis there; its strands over a large wall behind it are.
    #[test]
    fn a_veiled_object_keeps_the_analysis() {
        // 10 × 1: the person (0), its strands over the wall (1), the wall (2..5), the bike (6..9)
        let mut px: Vec<Vec<(u32, f32)>> = vec![vec![(PERSON, 1.0)]];
        px.extend((1..6).map(|_| vec![(WALL, 1.0)]));
        px.extend((6..10).map(|_| vec![(BIKE, 1.0)]));
        let mut p = planes(&px);
        // strands: 0.4 on one wall pixel of five (8 % of it: the wall here is small too, so the
        // test's wall is made of most of the image: below)
        let mut m = vec![0.0; 10];
        m[0] = 1.0;
        m[1] = 0.4;
        // a veil of 0.3 over three of the bike's four pixels
        m[6] = 0.3;
        m[7] = 0.3;
        m[8] = 0.3;
        let veiled = replace(&mut p, 10, 1, &[(vec![PERSON], m.clone())], None);
        // both the wall (0.4 / 5 = 8 %) and the bike (0.9 / 4) are above 2 % in so small an image
        assert_eq!(veiled[0].len(), 2);
        // a wall a hundred times larger: its share taken is small, the strands go in
        let w = 400;
        let mut px: Vec<Vec<(u32, f32)>> = vec![vec![(PERSON, 1.0)]];
        px.extend((1..w - 4).map(|_| vec![(WALL, 1.0)]));
        px.extend((0..4).map(|_| vec![(BIKE, 1.0)]));
        let mut p = planes(&px);
        let mut m = vec![0.0; w];
        m[0] = 1.0;
        m[1] = 0.4;
        m[w - 4] = 0.3;
        m[w - 3] = 0.3;
        m[w - 2] = 0.3;
        let veiled = replace(&mut p.clone(), w, 1, &[(vec![PERSON], m.clone())], None);
        assert_eq!(veiled, vec![vec![BIKE]]);
        // the bike as what the analysis gave to nobody: never kept
        assert_eq!(replace(&mut p.clone(), w, 1, &[(vec![PERSON], m.clone())], Some(BIKE)), vec![Vec::<u32>::new()]);
        let veiled = replace(&mut p, w, 1, &[(vec![PERSON], m)], None);
        assert_eq!(veiled, vec![vec![BIKE]]);
        let near = |a: f32, b: f32| (a - b).abs() < 1e-5;
        assert!(near(cov(&p, 1, PERSON), 0.4) && near(cov(&p, 1, WALL), 0.6));
        for i in w - 4..w {
            assert!(near(cov(&p, i, BIKE), 1.0) && near(cov(&p, i, PERSON), 0.0), "bike pixel {i}");
        }
    }

    #[test]
    fn labels_spread_to_the_nearest() {
        let lab = vec![0, 0, 0, 0, 0, 0, 0, 5];
        assert!(fill_labels(lab, 4, 2).iter().all(|&v| v == 5));
        let lab = vec![3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7];
        let f = fill_labels(lab, 4, 4);
        assert_eq!((f[0], f[1], f[4], f[15], f[14], f[11]), (3, 3, 3, 7, 7, 7));
        assert!(fill_labels(vec![0; 6], 3, 2).iter().all(|&v| v == 0));
    }

    #[test]
    fn resize_keeps_flat_and_aligns() {
        assert_eq!(resize(&[0.25; 4], 2, 2, 5, 3), vec![0.25; 15]);
        let r = resize(&[0.0, 1.0], 2, 1, 4, 1);
        assert!(r[0] == 0.0 && r[3] == 1.0 && r[1] < r[2]);
    }
}
