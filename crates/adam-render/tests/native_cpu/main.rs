//! The kernels computed in Rust on a processor device (adam_engine's native_cpu; `GEAR_COMP_NATIVE=0`
//! turns them off) give the images lavapipe gives with the WGSL kernels: to a half's last bit,
//! except where a case says how close it must be (`Fit`). Every case is rendered twice on the
//! processor, through lavapipe then with the Rust kernels, at levels 0 and 1, every tile, and
//! compared inside the image.
//!
//! The cases are in the other files of tests/native_cpu/, one per family of nodes. Modes
//! (`GEAR_COMP_TEST_NATIVE`):
//! - unset: the cases of basic.rs only (the most used kernels, a few seconds), for everyone's
//!   `cargo test`: lavapipe compiles each kernel it runs at its first use, about 40 s for them all;
//! - `quick`: every kernel in a few settings, and the test fails while a Rust kernel is dispatched
//!   by no case (the Linux CI job runs it; run it after changing a Rust kernel);
//! - `full`: every mode, every filter;
//! - `bench`: `full`, and every kernel timed per tile on a 1920 × 1080 plate, its compilation
//!   excluded, lavapipe against Rust (a Rust kernel earns its place by being faster).
//!
//! `GEAR_COMP_TEST_NATIVE_CASES=Bokeh,Merge` keeps only the cases whose name contains one of the words.
//! Skipped without a processor device (lavapipe). The regions test compares small reads
//! with a whole image on the same device.

mod basic;
mod color;
mod effects;
mod filters;
mod mattes;
mod regions;
mod render3d;

// The parity test changes the process-wide native kernel setting.
static DEVICE: std::sync::Mutex<()> = std::sync::Mutex::new(());

use adam_core::{level_size, tile_grid, TileCoord};
#[allow(unused_imports)]
pub use adam_engine::RGBA_F32;
use adam_engine::{Engine, NodeKind, NONE, RGBA};
use std::path::{Path, PathBuf};

/// Kernels checked in full mode only: k_raw's cases read a DNG through the RAW decoding library,
/// which the quick run does not need.
const FULL_ONLY: &[&str] = &["k_raw (native)"];

/// The case files, each adding its cases.
const FILES: &[fn(&mut Cases)] = &[basic::cases, render3d::cases, filters::cases, color::cases, effects::cases, mattes::cases];

/// How close a case must be.
#[derive(Clone, Copy, Debug)]
pub enum Fit {
    /// The same operations in the same order: at most a half's last bit apart (2e-3 relative),
    /// in at most 1 % of the values.
    Exact,
    /// Positions snapped to 1/64 pixel (Transform): a last-bit difference in a position (the
    /// device's compiler fuses multiply-adds where Rust does not) moves a sample by 1/64 pixel here
    /// and there, as between two graphics cards: at most 0.5 % of the values, 1e-5 on average, at
    /// most 0.15 (a 64th of the plate's highest step, its spot of 8, through a sharpening filter's
    /// lobes); `nearest`: the Impulse filter, where the nearest pixel can then be the neighbour.
    Resampled { nearest: bool },
    /// Geometry tested per sub-pixel sample (Render3D: the cards' edges, the shadows' tests): a
    /// last-bit difference in a position moves a sample in or out of a card or a shadow, so an
    /// edge pixel changes by that sample's share of the colour (all of it without antialiasing).
    /// At most 0.5 % of the values, 5e-5 on average, no bound on one value.
    Coverage,
    /// Hues of near-grey colours (the Grade's chain: a strong contrast, then its Color Mixer and
    /// Color Grading wheels): a hue barely defined turns a last-bit difference of the f32 value
    /// (lavapipe's exp2, log2 and cos are not Rust's to the last bit, the sections before it
    /// carry them) into up to a third of the mixer's luminance factor for a 1-ulp change of one
    /// channel; a few pixels then differ by more than a half's bit. At most 1 % of the values,
    /// 1e-5 on average, 1e-2 relative at most (seen: 0.2 %, 2.3e-6, 4.5e-3; each section alone
    /// is `Exact`).
    Hue,
    /// The Grade's chain with its perceptual Color Mixer (OKLCh) after a strong contrast: the
    /// colours the contrast pushes outside the visible ones (a channel below 0) have an Oklab LMS
    /// component near 0, where the cube root's slope has no bound, so a last-bit difference before
    /// it (lavapipe's exp2 and log2 are not Rust's) moves their hue and with it the ranges' factors;
    /// the Color Grading wheels then carry it on. At most 2 % of the values, 1e-5 on average, 0.15
    /// relative at most (seen: 1.1 %, 5.9e-6, 0.11; without the contrast the chain is within `Hue`,
    /// and the Color Mixer alone is `Exact`).
    Oklab,
    /// The film stock's arcsine shaping (Digital Film, `df_ends`): lavapipe's `asin` is an
    /// approximation, one half's last bit off in 9 % of the values on its own (Rust's is exact to
    /// an f32's), and (asin(2v − 1) + π/2) / π cancels near v = 0, where the difference becomes
    /// relative, which the 3D table carries on, steeper in places: at most two of a half's last
    /// bits apart (5e-3 relative; 4.0e-3 measured). How many values that touches depends on the
    /// picture: on the plate read whole (since the one-pass EXR read fills a plain RGBA file's
    /// two layers, #101) up to 18.5 % of them, 1.5e-5 on average; so at most 25 %, 2e-5.
    Arcsine,
}

/// What a case file builds its cases with, on one engine.
pub struct Cases<'a> {
    pub e: &'a mut Engine,
    /// 700 × 390 (3 × 2 tiles, the last column and row partial; 1920 × 1080 for the bench),
    /// float, with structure at every scale: a horizontal ramp in red, a checker in green, a
    /// pattern in blue, a bright spot (8), alpha from 0.5 to 1.
    pub plate: usize,
    /// The plate's size: images a case makes are best made this size.
    pub size: (usize, usize),
    /// The plate's size, another image: diagonal stripes in red and green, rings in blue, alpha
    /// from 0 to 1 along x (a case's second input).
    pub other: usize,
    dir: PathBuf,
    full: bool,
    checks: Vec<(String, Fit, usize, String)>,
}

impl Cases<'_> {
    /// The test's own folder (removed at the end): where a case writes the files it reads (a LUT).
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Every setting (`GEAR_COMP_TEST_NATIVE=full`), or a few per kernel.
    pub fn full(&self) -> bool {
        self.full
    }

    /// A node of `kind` with these inputs.
    pub fn node(&mut self, name: &str, kind: NodeKind, inputs: &[usize]) -> usize {
        self.e.graph.add(name, kind, inputs.iter().map(|&i| Some(i)).collect(), [0.0, 0.0])
    }

    /// The node's settings.
    pub fn params(&mut self, n: usize) -> &mut [f32; 16] {
        &mut self.e.graph.get_mut(n).unwrap().params
    }

    /// A Read of a float EXR of w × h made of `f(x, y)` (rgba, y down).
    pub fn image(&mut self, name: &str, w: usize, h: usize, f: impl Fn(usize, usize) -> [f32; 4]) -> usize {
        let path = self.dir.join(format!("{name}.exr"));
        let px: Vec<f32> = (0..h).flat_map(|y| (0..w).map(move |x| (x, y))).flat_map(|(x, y)| f(x, y)).collect();
        adam_exr::write_rgba(&path, w, h, &px, false).unwrap();
        let (src, keep) = self.e.read_file_as(&path, false).unwrap();
        self.e.graph.add(name, NodeKind::read(src, keep), vec![], [0.0, 0.0])
    }

    /// Compare node `n`, at levels 0 and 1.
    pub fn check(&mut self, name: &str, n: usize, fit: Fit) {
        self.check_layer(name, n, RGBA, fit);
    }

    /// Compare layer `layer` of node `n`, at levels 0 and 1. `RGBA_F32`: the plate and the other
    /// image as exact float (they are float EXRs), for the kernels' float paths.
    pub fn check_layer(&mut self, name: &str, n: usize, layer: &str, fit: Fit) {
        self.checks.push((format!("{name} ({layer})"), fit, n, layer.to_string()));
    }
}

fn plate(x: usize, y: usize, w: usize, h: usize) -> [f32; 4] {
    let spot = if (x as i32 - 200).abs() < 6 && (y as i32 - 120).abs() < 6 { 8.0 } else { 0.0 };
    let check = if (x / 23 + y / 17) % 2 == 0 { 0.8 } else { 0.1 };
    [x as f32 / w as f32 + spot, check, ((x * 7 + y * 3) % 11) as f32 / 11.0 + spot, 0.5 + 0.5 * (y as f32 / h as f32)]
}

fn other(x: usize, y: usize, w: usize, h: usize) -> [f32; 4] {
    let stripe = if (x + y) / 9 % 2 == 0 { 1.2 } else { 0.05 };
    let (dx, dy) = (x as f32 - w as f32 * 0.6, y as f32 - h as f32 * 0.4);
    let ring = 0.5 + 0.5 * ((dx * dx + dy * dy).sqrt() * 0.15).sin();
    [stripe, 1.25 - stripe, ring, x as f32 / (w - 1) as f32]
}

/// Layer `layer` of node `n` at `level`, every tile (a float tile's two slots one after the
/// other), the level's size and the time it took (its inputs included when not computed yet).
fn tiles(e: &mut Engine, n: usize, layer: &str, level: u32) -> Level {
    let (w, h) = e.graph.size(n, &e.sources);
    let (lw, lh) = level_size(w, h, level);
    let (tx, ty) = tile_grid(lw, lh);
    let coords: Vec<TileCoord> = (0..ty).flat_map(|y| (0..tx).map(move |x| TileCoord { tx: x, ty: y })).collect();
    let t = std::time::Instant::now();
    e.begin_frame();
    let refs = e.eval(n, layer, level, &coords);
    e.end_frame();
    // each slot alone: a float tile's second slot too, its words f32 instead of two halves
    let mut slots = Vec::new();
    for (c, r) in coords.iter().zip(&refs) {
        slots.push((*c, [r[0], NONE], r[1] != NONE));
        if r[1] != NONE {
            slots.push((*c, [r[1], NONE], true));
        }
    }
    let words = e.read_tiles_half(&slots.iter().map(|s| s.1).collect::<Vec<_>>());
    let tiles = slots.into_iter().zip(words).map(|((c, _, float), w)| (c, w, float)).collect();
    Level { w: lw, h: lh, tiles, secs: t.elapsed().as_secs_f64() }
}

struct Level {
    w: u32,
    h: u32,
    /// Each tile's words, and whether they are f32 (a float tile's slot) or two halves.
    tiles: Vec<(TileCoord, Vec<u32>, bool)>,
    secs: f64,
}

type Rendered = Vec<(String, Fit, Level)>;

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Smoke,
    Quick,
    Full,
    Bench,
}

/// Seconds and tiles of each kernel's dispatches (dispatch log, sync), by its name without
/// " (native)".
type Timed = std::collections::BTreeMap<String, (f64, usize)>;

/// Every case through lavapipe (`native` false) or with the Rust kernels, the dispatch log's
/// kernel names and, for the bench, the kernels' times; None without a processor device.
fn render(native: bool, dir: &Path, mode: Mode) -> Option<(Rendered, Vec<&'static str>, Timed)> {
    std::env::set_var("GEAR_COMP_NATIVE", if native { "1" } else { "0" });
    let pool = if mode == Mode::Bench { 4096 } else { 1024 };
    let (mut e, _, gpu) = adam_render::headless_engine_on(Some(pool), Some("cpu")).ok()?;
    assert!(gpu.contains("processor"), "{gpu}");
    if !native && mode != Mode::Smoke {
        // lavapipe compiles every kernel now, all at once, rather than one by one at first use
        e.compile_kernels();
    }
    let _ = adam_engine::dispatch_log::take();
    let size = if mode == Mode::Bench { (1920, 1080) } else { (700, 390) };
    let mut c =
        Cases { e: &mut e, plate: 0, size, other: 0, dir: dir.to_path_buf(), full: matches!(mode, Mode::Full | Mode::Bench), checks: Vec::new() };
    c.plate = c.image("Plate", size.0, size.1, |x, y| plate(x, y, size.0, size.1));
    c.other = c.image("Other", size.0, size.1, |x, y| other(x, y, size.0, size.1));
    for f in if mode == Mode::Smoke { &FILES[..1] } else { FILES } {
        f(&mut c);
    }
    let mut checks = std::mem::take(&mut c.checks);
    if let Some(only) = only_cases() {
        checks.retain(|(name, ..)| only.iter().any(|w| name.contains(w.as_str())));
    }
    let mut out = Vec::new();
    for (name, fit, n, layer) in &checks {
        for level in [0, 1] {
            out.push((format!("{name} level {level}"), *fit, tiles(&mut e, *n, layer, level)));
        }
    }
    let log = adam_engine::dispatch_log::take().into_iter().map(|(k, _)| k).collect();
    let mut timed = Timed::new();
    if mode == Mode::Bench {
        // each node alone at level 0, its inputs computed beforehand (their uploads and kernels
        // apart), every kernel compiled by the pass above (lavapipe compiles one at its first use);
        // the fastest of 3 passes, other programs taking the processor now and then
        for pass in 0..3 {
            e.clear_cache();
            let mut this = Timed::new();
            for (_, _, n, layer) in &checks {
                let inputs: Vec<usize> = e.graph.get(*n).map(|node| node.inputs.iter().flatten().copied().collect()).unwrap_or_default();
                for i in inputs {
                    tiles(&mut e, i, layer, 0);
                }
                let _ = adam_engine::dispatch_log::take_timed();
                tiles(&mut e, *n, layer, 0);
                for (k, tiles, secs) in adam_engine::dispatch_log::take_timed() {
                    let t = this.entry(k.trim_end_matches(" (native)").to_string()).or_default();
                    t.0 += secs;
                    t.1 += tiles;
                }
            }
            for (k, (secs, tiles)) in this {
                let t = timed.entry(k).or_insert((f64::MAX, tiles));
                if pass == 0 || secs < t.0 {
                    *t = (secs, tiles);
                }
            }
        }
    }
    let _ = adam_engine::dispatch_log::take_timed();
    Some((out, log, timed))
}

/// `GEAR_COMP_TEST_NATIVE_CASES=Bokeh,Merge`: only the cases whose name contains one of these words
/// (the check that every Rust kernel runs is then skipped).
fn only_cases() -> Option<Vec<String>> {
    let v = std::env::var("GEAR_COMP_TEST_NATIVE_CASES").ok()?;
    let words: Vec<String> = v.split(',').map(|w| w.trim().to_string()).filter(|w| !w.is_empty()).collect();
    (!words.is_empty()).then_some(words)
}

fn half(b: u32) -> f32 {
    half::f16::from_bits(b as u16).to_f32()
}

fn to_half(v: f32) -> f32 {
    half::f16::from_f32(v).to_f32()
}

#[test]
fn native_kernels_match_lavapipe() {
    let _guard = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let mode = match std::env::var("GEAR_COMP_TEST_NATIVE").as_deref() {
        Ok("quick") => Mode::Quick,
        Ok("full") => Mode::Full,
        Ok("bench") => Mode::Bench,
        _ => Mode::Smoke,
    };
    // the dispatch log: which kernels each run dispatched (and, for the bench, each one timed)
    std::env::set_var("GEAR_COMP_DISPATCH_LOG", if mode == Mode::Bench { "sync" } else { "1" });
    let dir = std::env::temp_dir().join(format!("adam_native_cpu_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let Some((reference, _, t_ref)) = render(false, &dir, mode) else {
        eprintln!("no processor device (lavapipe): skipped");
        return;
    };
    let (native, log, t_nat) = render(true, &dir, mode).expect("the same device twice");
    std::env::remove_var("GEAR_COMP_NATIVE");
    let _ = std::fs::remove_dir_all(&dir);
    let missing: Vec<&str> =
        adam_engine::native_kernel_labels().into_iter().filter(|k| !log.contains(k) && (mode != Mode::Quick || !FULL_ONLY.contains(k))).collect();
    assert!(
        missing.is_empty() || only_cases().is_some() || mode == Mode::Smoke,
        "Rust kernels no case dispatches (add one in tests/native_cpu/): {missing:?}"
    );
    assert_eq!(reference.len(), native.len());
    let mut failed = Vec::new();
    for ((case, fit, la), (_, _, lb)) in reference.iter().zip(&native) {
        let (w, h, a, b) = (&la.w, &la.h, &la.tiles, &lb.tiles);
        assert_eq!(a.len(), b.len(), "{case}: tile count");
        let (mut differ, mut worst, mut total, mut abs_sum, mut abs_max) = (0usize, 0f32, 0usize, 0f64, 0f32);
        for ((t, ta, float), (_, tb, _)) in a.iter().zip(b) {
            for (i, (&wa, &wb)) in ta.iter().zip(tb).enumerate() {
                // inside the image only: what a kernel leaves beyond it is never read
                let (x, y) = (t.tx * adam_core::TILE + (i as u32 / 2) % adam_core::TILE, t.ty * adam_core::TILE + i as u32 / 2 / adam_core::TILE);
                if x >= *w || y >= *h {
                    continue;
                }
                // a float word compared at a half's precision, as the halves are
                let values = if *float {
                    [(f32::from_bits(wa), f32::from_bits(wb)), (0.0, 0.0)]
                } else {
                    [(half(wa), half(wb)), (half(wa >> 16), half(wb >> 16))]
                };
                for &(x, y) in &values[..if *float { 1 } else { 2 }] {
                    let (x, y) = (to_half(x), to_half(y));
                    total += 1;
                    if x.to_bits() != y.to_bits() && !(x.is_nan() && y.is_nan()) {
                        differ += 1;
                        let d = (x - y).abs();
                        worst = worst.max(if d.is_nan() { f32::INFINITY } else { d / x.abs().max(1e-3) });
                        abs_sum += d as f64;
                        abs_max = abs_max.max(if d.is_nan() { f32::INFINITY } else { d });
                    }
                }
            }
        }
        let mean = abs_sum / total.max(1) as f64;
        let line = format!(
            "{case}: {differ} of {total} half values differ, worst {worst:.1e} relative, {abs_max:.1e} absolute, mean {mean:.1e}; lavapipe {:.0} ms, Rust {:.0} ms",
            la.secs * 1000.0,
            lb.secs * 1000.0
        );
        eprintln!("{line}");
        let ok = match *fit {
            Fit::Exact => worst <= 2e-3 && differ * 100 <= total,
            Fit::Resampled { nearest } => differ * 200 <= total && mean <= 1e-5 && (nearest || abs_max <= 0.15),
            Fit::Coverage => differ * 200 <= total && mean <= 5e-5,
            Fit::Hue => worst <= 1e-2 && differ * 100 <= total && mean <= 1e-5,
            Fit::Oklab => worst <= 0.15 && differ * 50 <= total && mean <= 1e-5,
            Fit::Arcsine => worst <= 5e-3 && differ * 4 <= total && mean <= 2e-5,
        };
        if !ok {
            failed.push(format!("{line} ({fit:?})"));
        }
    }
    if mode == Mode::Bench {
        eprintln!("\nkernel                ms per tile: lavapipe    Rust   (1920 x 1080, every case, level 0, compiled beforehand)");
        for label in adam_engine::native_kernel_labels() {
            let k = label.trim_end_matches(" (native)");
            let per = |t: &Timed| t.get(k).map(|(s, n)| 1000.0 * s / (*n).max(1) as f64);
            let (a, b) = (per(&t_ref), per(&t_nat));
            let ratio = a.zip(b).map_or(String::new(), |(a, b)| format!("{:.1}x", a / b.max(1e-9)));
            eprintln!("{k:22} {:>20} {:>7}   {ratio}", a.map_or("-".into(), |a| format!("{a:.2}")), b.map_or("-".into(), |b| format!("{b:.2}")));
        }
    }
    assert!(failed.is_empty(), "Rust kernels differ from lavapipe:\n{}", failed.join("\n"));
}
