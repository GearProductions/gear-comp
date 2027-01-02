//! real_pass: whole passes of the real models on a synthetic shot, written to files so that two
//! builds can be compared: the Matte model (warm-up, two clicks, the shot followed) and the
//! tracking guide (points followed through the shot), each model found in the folder given.
//!
//!   real_pass <models folder> <out folder> [frames] [--lifecycle]
//!   real_pass --compare <out folder A> <out folder B>
//!
//! `<models folder>` holds `matte/<name>` and `track/<name>`, as `models` beside Gear Comp does.
//! It RUNS THE MODELS ON THE GRAPHICS CARD: never run it on a machine whose card must be left
//! alone. Nothing runs it by itself (it is an example, not a test).
//!
//! The same source serves three builds. With ONNX Runtime (the default features) the models run
//! in this process, as in the official Gear Comp. Without it (`--no-default-features`) they run
//! through a helper program, as in the core Gear Comp: the program of the add-on found through
//! `GEAR_ADDONS` (as Gear Comp finds it), or the one `GEAR_COMP_AI_HELPER` names. And the lines
//! between the two `helper` marks below can be cut to build it in a tree from before the helper
//! programs (there, as an example of `adam-track`).
//!
//! `--lifecycle` (helper builds only): what the processes do. A program appears when a model
//! loads and is gone when it is dropped, two models run in two processes at once, and a program
//! killed during a pass gives an error, then is started again by the next call.
//!
//! The shot: 960 × 540, a textured ellipse sliding 9 px right and 3 px down a frame over a
//! textured background, the same numbers on every machine.

use std::path::{Path, PathBuf};
use std::time::Instant;

const W: usize = 960;
const H: usize = 540;

fn hash(i: i32, j: i32, seed: i32) -> f32 {
    let h = (i.wrapping_mul(73_856_093) ^ j.wrapping_mul(19_349_663) ^ seed.wrapping_mul(83_492_791)) as u32;
    (h.wrapping_mul(2_654_435_761) >> 8) as f32 / (1 << 24) as f32
}

/// Value noise, 0..1, with details every `cell` pixels.
fn tex(x: f32, y: f32, cell: f32, seed: i32) -> f32 {
    let (gx, gy) = (x / cell, y / cell);
    let (i, j, fx, fy) = (gx.floor() as i32, gy.floor() as i32, gx - gx.floor(), gy - gy.floor());
    let a = hash(i, j, seed) * (1.0 - fx) + hash(i + 1, j, seed) * fx;
    let b = hash(i, j + 1, seed) * (1.0 - fx) + hash(i + 1, j + 1, seed) * fx;
    a * (1.0 - fy) + b * fy
}

/// The ellipse's centre on frame `f` (pixels, y down).
fn centre(f: usize) -> [f32; 2] {
    [220.0 + 9.0 * f as f32, 200.0 + 3.0 * f as f32]
}

const RADII: [f32; 2] = [110.0, 80.0];

/// The first frame's clicks: one on the ellipse, then one on the background that is not it.
/// (One click alone gives the whole frame here: of the model's candidates the largest is kept,
/// and nothing says the textured background is not part of the object.) The second click also
/// sends the first one's mask back to the model, as any correction does.
fn clicks(c: [f32; 2]) -> [[f32; 3]; 2] {
    [[c[0], c[1], 1.0], [W as f32 - 60.0, H as f32 - 50.0, 0.0]]
}

/// Frame `f` in linear light (rgba, y down).
fn frame(f: usize) -> Vec<[f32; 4]> {
    let c = centre(f);
    (0..W * H)
        .map(|i| {
            let (x, y) = ((i % W) as f32, (i / W) as f32);
            let (dx, dy) = (x - c[0], y - c[1]);
            let display = if (dx / RADII[0]).powi(2) + (dy / RADII[1]).powi(2) < 1.0 {
                // the object: its own texture, which moves with it
                let v = 0.35 + 0.5 * (0.6 * tex(dx, dy, 9.0, 2) + 0.4 * tex(dx, dy, 37.0, 3));
                [v, v * 0.45, v * 0.3]
            } else {
                let v = 0.2 + 0.45 * (0.5 * tex(x, y, 11.0, 5) + 0.5 * tex(x, y, 53.0, 6));
                [v * 0.7, v, v * 0.85]
            };
            [display[0].powf(2.2), display[1].powf(2.2), display[2].powf(2.2), 1.0]
        })
        .collect()
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn median(t: &[f64]) -> f64 {
    let mut v = t.to_vec();
    v.sort_by(f64::total_cmp);
    if v.is_empty() {
        0.0
    } else {
        v[v.len() / 2]
    }
}

fn write_f32(path: &Path, data: &[f32]) -> anyhow::Result<()> {
    std::fs::write(path, data.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
    Ok(())
}

fn read_f32(path: &Path) -> anyhow::Result<Vec<f32>> {
    Ok(std::fs::read(path)?.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

/// The Matte model `dir` on the shot: its masks' logits (frames × LOW²) and a line per frame.
fn matte_pass(dir: &Path, name: &str, frames: usize, out: &Path, log: &mut Vec<String>) -> anyhow::Result<()> {
    let low = adam_matte::LOW;
    let t0 = Instant::now();
    let mut model = adam_matte::Model::load(dir)?;
    let load = ms(t0);
    let t0 = Instant::now();
    model.warm()?;
    let warm = ms(t0);
    let mut tracker = adam_matte::Tracker::new(frames);
    let (mut lows, mut lines) = (Vec::with_capacity(frames * low * low), Vec::new());
    let (mut t_encode, mut t_step) = (Vec::new(), Vec::new());
    let mut worst = 0f32;
    for f in 0..frames {
        let img = adam_matte::prepare(&frame(f), W, H);
        let c = centre(f);
        let t0 = Instant::now();
        let feats = model.encode(&img)?;
        t_encode.push(ms(t0));
        let t0 = Instant::now();
        let o = if f == 0 { tracker.click(&mut model, 0, &img, &feats, &clicks(c))? } else { tracker.follow(&mut model, f as i32, &feats, false)? };
        t_step.push(ms(t0));
        // where the mask is, against where the ellipse is (pixels of the frame)
        let (mut sx, mut sy, mut n) = (0f64, 0f64, 0f64);
        for (i, _) in o.low.iter().enumerate().filter(|(_, v)| **v > 0.0) {
            sx += (i % low) as f64 + 0.5;
            sy += (i / low) as f64 + 0.5;
            n += 1.0;
        }
        let (mx, my) = if n > 0.0 { ((sx / n) as f32 * W as f32 / low as f32, (sy / n) as f32 * H as f32 / low as f32) } else { (f32::NAN, f32::NAN) };
        let d = ((mx - c[0]).powi(2) + (my - c[1]).powi(2)).sqrt();
        if f > 0 {
            worst = worst.max(if d.is_finite() { d } else { 1e9 });
        }
        // the ellipse covers this share of the frame; the mask should too
        let share = n as f32 / (low * low) as f32;
        lines.push(format!("frame {f}: present {} iou {:.6} score {:.6} area {:.5} centre {mx:.1},{my:.1} ({d:.1} px from the ellipse's)", o.present, o.iou, o.score, share));
        lows.extend_from_slice(&o.low);
    }
    write_f32(&out.join(format!("matte_{name}.f32")), &lows)?;
    std::fs::write(out.join(format!("matte_{name}.txt")), lines.join("\n") + "\n")?;
    let truth = std::f32::consts::PI * RADII[0] * RADII[1] / (W * H) as f32;
    log.push(format!(
        "matte {name}: load {load:.0} ms, warm-up {warm:.0} ms, a frame: encode {:.1} ms + step {:.1} ms (middle values; first followed frame {:.0} ms); the mask's centre stays within {worst:.1} px of the ellipse's over {frames} frames (the ellipse is {:.4} of the frame, the last mask {})",
        median(&t_encode[1..]),
        median(&t_step[2..]),
        t_step.get(1).copied().unwrap_or(0.0),
        truth,
        lines.last().map(|l| l.split("area ").nth(1).unwrap_or("").split(' ').next().unwrap_or("")).unwrap_or(""),
    ));
    Ok(())
}

/// The points followed: three on the ellipse, three on the background (0..1, y down).
fn starts() -> Vec<[f32; 2]> {
    let c = centre(0);
    [[c[0], c[1]], [c[0] + 40.0, c[1]], [c[0], c[1] - 30.0], [100.0, 450.0], [800.0, 100.0], [700.0, 480.0]].iter().map(|p| [p[0] / W as f32, p[1] / H as f32]).collect()
}

/// The tracking guide `dir` on the shot: each point's position and visibility on each frame.
fn guide_pass(dir: &Path, name: &str, frames: usize, out: &Path, log: &mut Vec<String>) -> anyhow::Result<()> {
    let t0 = Instant::now();
    let mut model = adam_track::Model::load(dir)?;
    let load = ms(t0);
    let t0 = Instant::now();
    model.warm()?;
    let warm = ms(t0);
    let s = model.info.resolution;
    let pts = starts();
    let mut points = adam_track::Points::new(&model.info, &pts);
    let (mut all, mut t_step) = (Vec::new(), Vec::new());
    let (mut worst_obj, mut worst_back, mut hidden) = (0f32, 0f32, 0usize);
    for f in 0..frames {
        let picture = adam_track::prepare(&frame(f), W, H, s)?;
        let t0 = Instant::now();
        let seen = model.step(&mut points, &picture)?;
        t_step.push(ms(t0));
        for (k, sn) in seen.iter().enumerate() {
            all.extend([sn.pos[0], sn.pos[1], if sn.visible { 1.0 } else { 0.0 }]);
            let moved = if k < 3 { [9.0 * f as f32, 3.0 * f as f32] } else { [0.0, 0.0] };
            let want = [pts[k][0] * W as f32 + moved[0], pts[k][1] * H as f32 + moved[1]];
            let d = ((sn.pos[0] * W as f32 - want[0]).powi(2) + (sn.pos[1] * H as f32 - want[1]).powi(2)).sqrt();
            if !sn.visible {
                hidden += 1;
            } else if k < 3 {
                worst_obj = worst_obj.max(d);
            } else {
                worst_back = worst_back.max(d);
            }
        }
    }
    write_f32(&out.join(format!("guide_{name}.f32")), &all)?;
    log.push(format!(
        "guide {name} ({s} px): load {load:.0} ms, warm-up {warm:.0} ms, first step {:.0} ms, then {:.1} ms a step (middle value); over {frames} frames the points on the ellipse stay within {worst_obj:.1} px of the truth and those on the background within {worst_back:.1} px ({hidden} point-frames said hidden)",
        t_step[0],
        median(&t_step[2..]),
    ));
    Ok(())
}

/// The helper programs running now (their process numbers), by the program's file name.
fn helper_processes() -> Vec<u32> {
    let out = std::process::Command::new("tasklist").args(["/FI", "IMAGENAME eq gear-comp-masks.exe", "/FO", "CSV", "/NH"]).output();
    let Ok(out) = out else { return Vec::new() };
    String::from_utf8_lossy(&out.stdout).lines().filter_map(|l| l.split(',').nth(1).and_then(|p| p.trim_matches('"').parse().ok())).collect()
}

fn kill(pid: u32) {
    let _ = std::process::Command::new("taskkill").args(["/F", "/PID", &pid.to_string()]).output();
}

/// The graphics card's memory in use, in MiB, when the card's tool is there.
fn card_memory() -> String {
    std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        .output()
        .ok()
        .map(|o| format!("{} MiB", String::from_utf8_lossy(&o.stdout).trim()))
        .unwrap_or_else(|| "unknown".into())
}

/// Waits until `n` helper programs run (a process takes a moment to go), at most five seconds.
fn settle(n: usize) -> Vec<u32> {
    for _ in 0..50 {
        let p = helper_processes();
        if p.len() == n {
            return p;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    helper_processes()
}

/// What the helper programs do while models load, run side by side, die and are dropped.
fn lifecycle(root: &Path, log: &mut Vec<String>) -> anyhow::Result<()> {
    let matte_dir = adam_matte::MODELS.iter().map(|(n, _)| root.join("matte").join(n)).find(|d| d.join("encoder.onnx").is_file());
    let guide_dir = adam_track::MODELS.iter().rev().map(|(n, _)| root.join("track").join(n)).find(|d| d.join("step.onnx").is_file());
    let (Some(matte_dir), Some(guide_dir)) = (matte_dir, guide_dir) else { anyhow::bail!("the lifecycle run needs a Matte model and a tracking guide") };
    let mut say = |s: String| {
        println!("{s}");
        log.push(s);
    };
    say(format!("lifecycle: {} helper program(s) running before any model loads, card memory {}", settle(0).len(), card_memory()));

    // one model, one process
    let t0 = Instant::now();
    let mut model = adam_matte::Model::load(&matte_dir)?;
    let load = ms(t0);
    let one = settle(1);
    say(format!("lifecycle: the Matte model loaded in {load:.0} ms (the helper may stay silent 300 s): {} helper program(s) running, card memory {}", one.len(), card_memory()));
    model.warm()?;

    // a second model at once: a second process, and both answer in turn
    let mut guide = adam_track::Model::load(&guide_dir)?;
    let two = settle(2);
    let s = guide.info.resolution;
    let mut points = adam_track::Points::new(&guide.info, &starts());
    let mut tracker = adam_matte::Tracker::new(64);
    let mut both = 0;
    for f in 0..6 {
        let rgba = frame(f);
        let img = adam_matte::prepare(&rgba, W, H);
        let feats = model.encode(&img)?;
        let c = centre(f);
        let o = if f == 0 { tracker.click(&mut model, 0, &img, &feats, &clicks(c))? } else { tracker.follow(&mut model, f as i32, &feats, false)? };
        let seen = guide.step(&mut points, &adam_track::prepare(&rgba, W, H, s)?)?;
        if o.present && seen.len() == starts().len() {
            both += 1;
        }
    }
    say(format!("lifecycle: with the tracking guide loaded too: {} helper program(s) running, card memory {}; {both} of 6 frames answered by both models in turn", two.len(), card_memory()));

    // the Matte model's program killed between two frames
    let matte_pid: Vec<u32> = two.iter().copied().filter(|p| one.contains(p)).collect();
    let guide_pid: Vec<u32> = two.iter().copied().filter(|p| !one.contains(p)).collect();
    for p in &matte_pid {
        kill(*p);
    }
    std::thread::sleep(std::time::Duration::from_millis(300));
    let rgba = frame(6);
    let img = adam_matte::prepare(&rgba, W, H);
    let first = match model.encode(&img) {
        Ok(feats) => match tracker.follow(&mut model, 6, &feats, false) {
            Ok(o) => format!("the next frame was simply answered (present {}): the program was started again by the call", o.present),
            Err(e) => format!("the next frame's encode started the program again, then its follow failed: {e:#}"),
        },
        Err(e) => format!("the next call failed: {e:#}"),
    };
    say(format!("lifecycle: the Matte model's program killed between two frames: {first}"));
    let mut after = 0;
    for f in 7..12 {
        let img = adam_matte::prepare(&frame(f), W, H);
        match model.encode(&img).and_then(|feats| tracker.follow(&mut model, f as i32, &feats, false)) {
            Ok(o) if o.present => after += 1,
            Ok(_) => {}
            Err(e) => say(format!("lifecycle: frame {f} after the kill: {e:#}")),
        }
    }
    say(format!("lifecycle: {after} of the 5 frames after it followed, {} helper program(s) running", settle(2).len()));

    // killed while a call is in flight
    let before = helper_processes();
    let victims: Vec<u32> = before.iter().copied().filter(|p| !guide_pid.contains(p)).collect();
    let killer = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(15));
        for p in victims {
            kill(p);
        }
    });
    let img = adam_matte::prepare(&frame(12), W, H);
    let mut errors = Vec::new();
    let mut answered = 0;
    for _ in 0..40 {
        match model.encode(&img) {
            Ok(_) => answered += 1,
            Err(e) => {
                errors.push(format!("{e:#}"));
                break;
            }
        }
    }
    let _ = killer.join();
    say(format!("lifecycle: the Matte model's program killed during a run of encodes: {answered} answered, then: {}", errors.first().cloned().unwrap_or_else(|| "no error (the kill fell between two calls)".into())));
    let again = model.encode(&img).and_then(|feats| tracker.follow(&mut model, 12, &feats, false));
    say(format!("lifecycle: the call after that error: {}", match again { Ok(o) => format!("answered (present {})", o.present), Err(e) => format!("{e:#}") }));

    // the guide's program killed: the run's memory was there
    for p in &guide_pid {
        kill(*p);
    }
    std::thread::sleep(std::time::Duration::from_millis(300));
    let picture = adam_track::prepare(&frame(6), W, H, s)?;
    let lost = match guide.step(&mut points, &picture) {
        Ok(_) => "the old points were answered (unexpected: their memory was in the dead process)".to_string(),
        Err(e) => format!("{e:#}"),
    };
    say(format!("lifecycle: the guide's program killed: the run's next step says: {lost}"));
    let mut fresh = adam_track::Points::new(&guide.info, &starts());
    let restarted = match guide.step(&mut fresh, &picture) {
        Ok(seen) => format!("answered ({} points)", seen.len()),
        Err(e) => format!("{e:#}"),
    };
    say(format!("lifecycle: a new run of points on the same model: {restarted}; {} helper program(s) running", settle(2).len()));

    // dropped: the processes go, and the card's memory comes back
    drop(points);
    drop(fresh);
    drop(guide);
    let left = settle(1).len();
    say(format!("lifecycle: the guide dropped: {left} helper program(s) running, card memory {}", card_memory()));
    drop(tracker);
    drop(model);
    let left = settle(0).len();
    std::thread::sleep(std::time::Duration::from_millis(1500));
    say(format!("lifecycle: every model dropped: {left} helper program(s) running, card memory {}", card_memory()));
    Ok(())
}

/// Two out folders compared file by file.
fn compare(a: &Path, b: &Path) -> anyhow::Result<()> {
    let mut names: Vec<String> = std::fs::read_dir(a)?.flatten().map(|e| e.file_name().to_string_lossy().to_string()).filter(|n| n.ends_with(".f32")).collect();
    names.sort();
    if names.is_empty() {
        anyhow::bail!("no .f32 file in {}", a.display());
    }
    for name in names {
        if !b.join(&name).is_file() {
            println!("{name}: only in {}", a.display());
            continue;
        }
        let (x, y) = (read_f32(&a.join(&name))?, read_f32(&b.join(&name))?);
        if x.len() != y.len() {
            println!("{name}: {} values against {}", x.len(), y.len());
            continue;
        }
        let (mut differ, mut flips, mut worst, mut range, mut sum) = (0usize, 0usize, 0f32, 0f32, 0f64);
        for (p, q) in x.iter().zip(&y) {
            range = range.max(p.abs());
            if p.to_bits() != q.to_bits() {
                differ += 1;
                worst = worst.max((p - q).abs());
                sum += (p - q).abs() as f64;
                if (*p > 0.0) != (*q > 0.0) {
                    flips += 1;
                }
            }
        }
        if differ == 0 {
            println!("{name}: {} values, the same to the bit", x.len());
        } else if name.starts_with("matte_") {
            println!(
                "{name}: {} values, {differ} differ: largest difference {worst:e}, mean {:e} (logits up to {range:.2}); {flips} mask pixels on the other side ({:.5} % of them)",
                x.len(),
                sum / x.len() as f64,
                100.0 * flips as f64 / x.len() as f64
            );
        } else {
            // positions are 0..1 across the frame: in pixels of its width
            println!("{name}: {} values, {differ} differ: largest difference {worst:e} ({:.4} px of the {W} wide frame), mean {:e}", x.len(), worst * W as f32, sum / x.len() as f64);
        }
    }
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("--compare") {
        let (Some(a), Some(b)) = (args.get(1), args.get(2)) else { anyhow::bail!("usage: real_pass --compare <out folder A> <out folder B>") };
        return compare(Path::new(a), Path::new(b));
    }
    let plain: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    let (Some(root), Some(out)) = (plain.first().map(PathBuf::from), plain.get(1).map(PathBuf::from)) else {
        anyhow::bail!("usage: real_pass <models folder> <out folder> [frames] [--lifecycle]");
    };
    let frames: usize = plain.get(2).and_then(|s| s.parse().ok()).unwrap_or(40).clamp(4, 60);
    std::fs::create_dir_all(&out)?;
    let mut log: Vec<String> = Vec::new();

    #[allow(unused_mut)]
    let mut helpers: Vec<String> = Vec::new();
    // >>> helper: the helper programs, where the models are not in this process
    if !cfg!(all(windows, feature = "onnx")) {
        use adam_matte::helper::{set_helper, Program, SLOTS};
        if let Some(path) = std::env::var_os("GEAR_COMP_AI_HELPER").map(PathBuf::from) {
            for slot in SLOTS {
                set_helper(slot, Some(Program { path: path.clone(), args: Vec::new(), app: "gear-comp".into() }));
                helpers.push(format!("{slot}: {} (GEAR_COMP_AI_HELPER)", path.display()));
            }
        } else {
            // as Gear Comp does: the add-ons in use, a program per model
            let app = gear_addon::App::running("gear-comp", env!("CARGO_PKG_VERSION"))?;
            let scan = gear_addon::scan(&app);
            for (addon, p) in scan.provided(&app, &gear_addon::Kind::Helper) {
                if SLOTS.contains(&p.slot.as_str()) && p.path.is_file() && adam_matte::helper::helper(&p.slot).is_none() {
                    helpers.push(format!("{}: {} (add-on {} {})", p.slot, p.path.display(), addon.id(), addon.version()));
                    set_helper(&p.slot, Some(Program { path: p.path, args: Vec::new(), app: "gear-comp".into() }));
                }
            }
        }
        if helpers.is_empty() {
            anyhow::bail!("this build has no ONNX Runtime and no helper program was found: name an add-ons folder in GEAR_ADDONS, or the program in GEAR_COMP_AI_HELPER");
        }
    }
    // <<< helper
    log.push(if helpers.is_empty() { "the models run in this process (ONNX Runtime)".to_string() } else { format!("the models run in helper programs:\n  {}", helpers.join("\n  ")) });
    println!("{}", log[0]);

    for (name, _) in adam_matte::MODELS {
        let dir = root.join("matte").join(name);
        if dir.join("encoder.onnx").is_file() {
            let before = log.len();
            matte_pass(&dir, name, frames, &out, &mut log)?;
            println!("{}", log[before..].join("\n"));
        } else {
            log.push(format!("matte {name}: not in {}", dir.display()));
        }
    }
    for (name, _) in adam_track::MODELS {
        let dir = root.join("track").join(name);
        if dir.join("step.onnx").is_file() {
            let before = log.len();
            guide_pass(&dir, name, frames, &out, &mut log)?;
            println!("{}", log[before..].join("\n"));
        } else {
            log.push(format!("guide {name}: not in {}", dir.display()));
        }
    }
    for (what, file) in [
        ("the Auto Cryptomatte model", root.join("aicrypto").join("image_encoder.onnx")),
        ("the subjects' edge model", root.join("birefnet").join("birefnet_hr_matting_2048.onnx")),
    ] {
        if !file.is_file() {
            log.push(format!("{what}: not there ({}), not run", file.display()));
        } else {
            log.push(format!("{what}: there, but this program does not run it"));
        }
    }
    if args.iter().any(|a| a == "--lifecycle") {
        if helpers.is_empty() {
            log.push("lifecycle: nothing to see, the models run in this process".to_string());
        } else {
            lifecycle(&root, &mut log)?;
        }
    }
    std::fs::write(out.join("summary.txt"), log.join("\n") + "\n")?;
    println!("written in {}", out.display());
    Ok(())
}
