//! The real models, in this process and through the helper program, on the same inputs: each
//! function of the Matte model and of the tracking guide answered both ways, the answers
//! compared and each call timed.
//!
//! This is the only test that runs a model, and it runs nowhere by accident: it needs a build
//! with ONNX Runtime AND the variable `GEAR_COMP_AI_MODELS` naming a folder that holds `matte/<name>`
//! and `track/<name>` (as `models` beside Gear Comp does). Without the variable it says so and
//! passes. It uses the graphics card: never set the variable on a machine whose card must be
//! left alone, and never in CI.
//!
//!   $env:GEAR_COMP_AI_MODELS = "C:\models"; cargo test --release -p adam-ai-helper --test real -- --nocapture
#![cfg(all(windows, feature = "onnx"))]

use adam_matte::helper::Program;
use adam_matte::serve::probe;
use std::path::{Path, PathBuf};
use std::time::Instant;

const SIDE: usize = adam_matte::SIDE;
const LOW: usize = adam_matte::LOW;
const HW: usize = 64 * 64;

fn program() -> Program {
    Program { path: PathBuf::from(env!("CARGO_BIN_EXE_gear-comp-masks")), args: Vec::new(), app: "gear-comp".into() }
}

/// Numbers a test can make again: a small generator, the same on every machine.
fn noise(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 8) as f32 / (1 << 24) as f32 * 2.0 - 1.0
        })
        .collect()
}

/// A picture for the Matte model [3, SIDE²], already in its own values: a soft background and a
/// textured disc at (`cx`, `cy`).
fn picture(cx: f32, cy: f32) -> Vec<f32> {
    let grain = noise(SIDE * SIDE, 7);
    let mut img = vec![0f32; 3 * SIDE * SIDE];
    for y in 0..SIDE {
        for x in 0..SIDE {
            let i = y * SIDE + x;
            let (dx, dy) = (x as f32 - cx, y as f32 - cy);
            let inside = dx * dx + dy * dy < 150.0 * 150.0;
            let back = 0.3 * ((x as f32 * 0.013).sin() + (y as f32 * 0.009).cos());
            let g = grain[((y / 4) * SIDE + x / 4) % grain.len()] * 0.25;
            let c = if inside { [1.4 + g + 0.4 * (dx * 0.05).sin(), -0.6 + g, -0.9 + 0.3 * (dy * 0.07).cos()] } else { [back + g, back + 0.2 + g, back - 0.1 + g] };
            for k in 0..3 {
                img[k * SIDE * SIDE + i] = c[k];
            }
        }
    }
    img
}

/// [C, 64, 64] as tokens [4096][C], as the tracker gives a memory to the model.
fn tokens(x: &[f32], c: usize) -> Vec<f32> {
    let mut o = vec![0f32; x.len()];
    for k in 0..c {
        for i in 0..HW {
            o[i * c + k] = x[k * HW + i];
        }
    }
    o
}

/// One line of the comparison, and whether the two arrays are the same to the bit.
fn compare(what: &str, here: &[f32], there: &[f32]) -> bool {
    assert_eq!(here.len(), there.len(), "{what}: sizes");
    let mut worst = 0f32;
    let (mut differ, mut flips) = (0usize, 0usize);
    let mut range = 0f32;
    for (a, b) in here.iter().zip(there) {
        assert!(a.is_finite() && b.is_finite(), "{what}: a value that is not a number");
        range = range.max(a.abs());
        if a.to_bits() != b.to_bits() {
            differ += 1;
            worst = worst.max((a - b).abs());
            if (*a > 0.0) != (*b > 0.0) {
                flips += 1;
            }
        }
    }
    if differ == 0 {
        println!("    {what}: {} values, the same to the bit", here.len());
    } else {
        println!("    {what}: {} values, {differ} differ, largest difference {worst:e} (values up to {range:.3}), {flips} of another sign", here.len());
    }
    differ == 0
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// The time of `f`, the middle one of five runs after a first one that does not count.
fn timed<T>(mut f: impl FnMut() -> T) -> (T, f64) {
    timed_call(|| {
        let t = Instant::now();
        (f(), ms(t))
    })
}

fn timed_call<T>(mut f: impl FnMut() -> (T, f64)) -> (T, f64) {
    let mut out = f();
    let mut t = Vec::new();
    for _ in 0..5 {
        out = f();
        t.push(out.1);
    }
    t.sort_by(f64::total_cmp);
    (out.0, t[2])
}

fn matte(dir: &Path) {
    println!("  Matte model {}", dir.display());
    let consts = std::fs::read(dir.join("consts.bin")).unwrap();
    let consts: Vec<f32> = consts.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let no_mem = &consts[7 * 64..];

    let t0 = Instant::now();
    let mut here = probe::MatteHere::load(dir).unwrap();
    let load_here = ms(t0);
    let t0 = Instant::now();
    let mut there = probe::Matte::load(program(), dir).unwrap();
    let load_there = ms(t0);
    println!("    load: {load_here:.0} ms here, {load_there:.0} ms through the helper (its process started and the model loaded)");

    let mut same = true;
    let mut times: Vec<(&str, f64, f64)> = Vec::new();

    // a first frame, seen without memory and clicked
    let img = picture(400.0, 520.0);
    let (fh, th) = timed(|| here.encode(&img).unwrap());
    let (ft, tt) = timed(|| there.encode(&img).unwrap());
    times.push(("encode", th, tt));
    same &= compare("encode: feat", fh.feat(), &there.feat(&ft).unwrap());

    let mut pix = fh.feat().to_vec();
    for k in 0..256 {
        for v in &mut pix[k * HW..(k + 1) * HW] {
            *v += no_mem[k];
        }
    }
    let (coords, labels) = (vec![400.0, 520.0], vec![1.0]);
    let (dh, th) = timed(|| here.decode(pix.clone(), &fh, coords.clone(), labels.clone(), None).unwrap());
    let (dt, tt) = timed(|| there.first(no_mem, &ft, coords.clone(), labels.clone()).unwrap());
    times.push(("decode (a click)", th, tt));
    same &= compare("decode: masks", &dh.0, &dt.0);
    same &= compare("decode: iou", &dh.1, &dt.1);
    same &= compare("decode: pointers", &dh.2, &dt.2);
    same &= compare("decode: object score", &[dh.3], &[dt.3]);
    // the model found something under the click, both ways: one of its candidates holds it
    let n = LOW * LOW;
    let under = |m: &[f32]| (0..4).any(|k| m[k * n + 130 * LOW + 100] > 0.0);
    assert!(under(&dh.0), "no mask under the click in this process");
    assert!(under(&dt.0), "no mask under the click through the helper");

    let low = dh.0[n..2 * n].to_vec();
    let (rh, th) = timed(|| here.remember(&fh, &low, true, dh.3).unwrap());
    let (rt, tt) = timed(|| there.remember(&ft, &low, true, dh.3).unwrap());
    times.push(("remember", th, tt));
    same &= compare("remember: memory", &tokens(&rh.0, 64), rt.0.data());
    same &= compare("remember: position", &tokens(&rh.1, 64).repeat(7), rt.1.data());

    let t = vec![0.0, 1.0 / 15.0, 2.0 / 15.0];
    let (ph, th) = timed(|| here.ptr_pos(t.clone()).unwrap());
    let (pt, tt) = timed(|| there.ptr_pos(t.clone()).unwrap());
    times.push(("ptr_pos", th, tt));
    same &= compare("ptr_pos", &ph, &pt);

    // the next frame, seen with that memory and followed with no click
    let (mem, mem_pos) = (tokens(&rh.0, 64), tokens(&rh.1, 64));
    let ptr = dh.2[256..512].to_vec();
    let ptr_pos: Vec<f32> = (0..4).flat_map(|_| ph[..64].to_vec()).collect();
    let img2 = picture(420.0, 510.0);
    let fh2 = here.encode(&img2).unwrap();
    let ft2 = there.encode(&img2).unwrap();
    same &= compare("encode (next frame): feat", fh2.feat(), &there.feat(&ft2).unwrap());
    let (ah, th) = timed(|| here.attend(&fh2, mem.clone(), mem_pos.clone(), ptr.clone(), ptr_pos.clone()).unwrap());
    let mut attend = || there.attend(&ft2, &[(&rt.0, 0)], &rt.1, ptr.clone(), ptr_pos.clone()).unwrap();
    let (at2, tt) = timed(&mut attend);
    times.push(("attend (one memory)", th, tt));
    same &= compare("attend: pix", &ah, &there.inspect(&at2).unwrap());
    let (dh2, th) = timed(|| here.decode(ah.clone(), &fh2, vec![0.0, 0.0], vec![-1.0], None).unwrap());
    // Each decode consumes its fused features. Prepare the next set outside the timer.
    let (dt2, tt) = timed_call(|| {
        let pix = there.attend(&ft2, &[(&rt.0, 0)], &rt.1, ptr.clone(), ptr_pos.clone()).unwrap();
        let start = Instant::now();
        (there.decode(pix, &ft2, vec![0.0, 0.0], vec![-1.0], None).unwrap(), ms(start))
    });
    times.push(("decode (followed)", th, tt));
    same &= compare("decode (followed): masks", &dh2.0, &dt2.0);
    same &= compare("decode (followed): object score", &[dh2.3], &[dt2.3]);
    // the mask the tracker would keep, as a matte: how many of its pixels fall on the other side
    let (mh, mt) = (&dh2.0[..n], &dt2.0[..n]);
    let flips = mh.iter().zip(mt).filter(|(a, b)| (**a > 0.0) != (**b > 0.0)).count();
    println!("    the followed mask: {} pixels of {n} inside, {flips} on the other side through the helper", mh.iter().filter(|v| **v > 0.0).count());
    assert!(flips * 1000 <= n, "the helper's followed mask is not this process's: {flips} pixels of {n}");

    for (what, h, t) in &times {
        println!("    time, {what}: {h:.1} ms here, {t:.1} ms through the helper ({:+.1} ms)", t - h);
    }
    println!("    {}", if same { "every answer the same to the bit" } else { "not every answer the same to the bit (see above)" });
}

fn guide(dir: &Path) {
    println!("  tracking guide {}", dir.display());
    let info = adam_track::Info::read(dir).unwrap();
    let s = info.resolution;
    let t0 = Instant::now();
    let mut here = adam_track::serve::probe::GuideHere::load(dir).unwrap();
    let load_here = ms(t0);
    let t0 = Instant::now();
    let mut there = adam_track::serve::probe::Guide::load(program(), dir).unwrap();
    let load_there = ms(t0);
    println!("    load: {load_here:.0} ms here, {load_there:.0} ms through the helper");

    // value noise sliding 3 px a frame to the right on the 256 picture, as the crate's own test
    let hash = |i: i32, j: i32| ((i.wrapping_mul(73_856_093) ^ j.wrapping_mul(19_349_663)) as u32 % 1000) as f32 / 1000.0;
    let tex = |x: f32, y: f32| {
        let (gx, gy) = (x / 4.0, y / 4.0);
        let (i, j, fx, fy) = (gx.floor() as i32, gy.floor() as i32, gx - gx.floor(), gy - gy.floor());
        let a = hash(i, j) * (1.0 - fx) + hash(i + 1, j) * fx;
        let b = hash(i, j + 1) * (1.0 - fx) + hash(i + 1, j + 1) * fx;
        0.2 + 0.6 * (a * (1.0 - fy) + b * fy)
    };
    let frame = |f: usize| -> Vec<f32> {
        (0..s * s)
            .flat_map(|i| {
                let (x, y) = ((i % s) as f32 * 256.0 / s as f32, (i / s) as f32 * 256.0 / s as f32);
                let v = tex(x - 3.0 * f as f32, y);
                [v * 2.0 - 1.0, v * 1.6 - 1.0, v * 1.2 - 1.0]
            })
            .collect()
    };
    let starts = [[0.3f32, 0.4f32], [0.6, 0.55], [0.2, 0.8]];
    let mut ph = adam_track::Points::new(&info, &starts);
    let mut pt = adam_track::Points::new(&info, &starts);
    let (mut same, mut worst) = (true, 0f32);
    let (mut th, mut tt) = (Vec::new(), Vec::new());
    let steps = 12;
    for f in 0..steps {
        let fr = frame(f);
        let t0 = Instant::now();
        let a = here.step(&info, &mut ph, &fr).unwrap();
        th.push(ms(t0));
        let t0 = Instant::now();
        let b = there.step(&info, &mut pt, &fr).unwrap();
        tt.push(ms(t0));
        let real = starts.len() * 2;
        let ok = a.0.iter().zip(&b.0).all(|(x, y)| x.to_bits() == y.to_bits()) && a.1.iter().zip(&b.1).all(|(x, y)| x.to_bits() == y.to_bits());
        same &= ok;
        for (x, y) in a.0[..real].iter().zip(&b.0[..real]) {
            worst = worst.max((x - y).abs());
        }
        // both follow the slide: 3 px a frame of the 256 picture, to the right
        for (k, start) in starts.iter().enumerate() {
            for (name, tracks, visible) in [("here", &a.0, &a.1), ("the helper", &b.0, &b.1)] {
                let (x, y) = (tracks[2 * k + 1] / info.query_space, tracks[2 * k] / info.query_space);
                let d = ((x - (start[0] + f as f32 * 3.0 / 256.0)).powi(2) + (y - start[1]).powi(2)).sqrt() * 256.0;
                assert!(visible[k] > 0.0 && d < 2.0, "frame {f} point {k}, {name}: {d:.2} px from the truth");
            }
        }
    }
    let mid = |t: &[f64]| {
        let mut v = t[2..].to_vec();
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let (step_here, step_there) = (mid(&th), mid(&tt));
    println!("    {steps} steps of {} points: {}", starts.len(), if same { "every answer the same to the bit".to_string() } else { format!("not the same to the bit: the run's points differ by at most {worst:e} of the {} of the query space", info.query_space) });
    println!("    time, first step: {:.0} ms here, {:.0} ms through the helper; then a step: {step_here:.1} ms here, {step_there:.1} ms through the helper", th[0], tt[0]);
    assert!(worst < 0.05, "the helper's points are not this process's: {worst} of {}", info.query_space);
}

#[test]
fn the_real_models_answer_the_same_through_the_helper() {
    let Some(root) = std::env::var_os("GEAR_COMP_AI_MODELS").map(PathBuf::from) else {
        eprintln!("GEAR_COMP_AI_MODELS not set: no model is run (this test needs the models and a graphics card)");
        return;
    };
    println!("models in {}", root.display());
    let mut ran = 0;
    for (name, _) in adam_matte::MODELS {
        let dir = root.join("matte").join(name);
        if dir.join("encoder.onnx").is_file() {
            matte(&dir);
            ran += 1;
        } else {
            println!("  no Matte model {name} in {}: skipped", dir.display());
        }
    }
    for (name, _) in adam_track::MODELS {
        let dir = root.join("track").join(name);
        if adam_track::FILES.iter().all(|f| dir.join(f).is_file()) {
            guide(&dir);
            ran += 1;
        } else {
            println!("  no tracking guide {name} in {}: skipped", dir.display());
        }
    }
    // a model of models/aicrypto is a folder of its own there, as the Matte models are
    let folders = std::fs::read_dir(root.join("aicrypto")).into_iter().flatten().flatten().map(|e| e.path());
    let crypto = folders.into_iter().find(|d| d.join("image_encoder.onnx").is_file());
    let edges = Some(root.join("birefnet")).filter(|d| d.join(adam_matte::birefnet::FILE).is_file());
    for (what, found, place) in [("Auto Cryptomatte model", crypto, "aicrypto"), ("edge model", edges, "birefnet")] {
        match found {
            None => println!("  no {what} in {}: not compared", root.join(place).display()),
            Some(dir) => println!("  an {what} is in {}: this test does not compare it yet", dir.display()),
        }
    }
    assert!(ran > 0, "GEAR_COMP_AI_MODELS names a folder with no model in matte/ or track/");
    // nothing of ours is left running: every model above was dropped with its process
    std::thread::sleep(std::time::Duration::from_millis(500));
}
