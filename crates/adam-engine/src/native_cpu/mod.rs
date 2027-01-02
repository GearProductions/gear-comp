//! Kernels computed in Rust on a processor device (soft_gpu), instead of through lavapipe.
//! lavapipe runs the WGSL kernels as SIMD code in which every storage read is a gather, one lane
//! at a time: on a 1080p comp (grade, blur, glow, transform, sharpen, merge; i7-14700K) a frame
//! took 1.3 s, 0.53 s of it in the blur passes. On a processor device the "video memory" is the
//! machine's: the pool buffers are mappable there (soft_gpu::device_features), and these kernels
//! read their input tiles and write their output tiles in the pool's own memory
//! (Engine::native_dispatch), where the following dispatches find them as if a kernel had written
//! them. With every kernel here a 1080p comp takes 0.28 s a frame (the card: 0.14 s), the first
//! one 0.5 s instead of 2.5 (lavapipe compiles each kernel at its first use). On a graphics card none
//! of this runs: the engine's table of Rust kernels is empty there.
//!
//! Each function follows its WGSL kernel operation for operation (same sampling at the borders,
//! same order of the sums), so the result matches the kernel to the rounding of `exp`, `pow` and
//! of the multiply-adds lavapipe fuses: at most one half's last bit apart, in under 1 % of the
//! values; the transform's positions snapped to 1/64 pixel then move a sample by a 64th here and
//! there, 1e-6 on average (adam-render tests/native_cpu.rs).
//!
//! Switches: `ADAM_NATIVE=0` runs every kernel through lavapipe; `ADAM_NATIVE_SKIP=k_blur,k_warp`
//! only those (to find which Rust kernel a difference comes from).
//!
//! Adding a kernel:
//! 1. A file here with `pub(super) fn <name>_tile(j: &Job, cx: &Cx, out: &mut [u32])` that
//!    computes the job's output tile from `cx.tile(slot)` and `cx.aux`, following the WGSL
//!    kernel line by line (helpers of kernels.wgsl under the same names in `px`).
//! 2. Its line in `natives!` below, with an empty fingerprint; then
//!    `ADAM_BLESS=1 cargo test -p adam-engine native_cpu` fills it in.
//! 3. A case in adam-render's tests/native_cpu (one of its files) that dispatches it:
//!    `ADAM_TEST_NATIVE=quick cargo test -p adam-render --test native_cpu` compares it with
//!    lavapipe and fails while a kernel of the table is dispatched by no case (without the
//!    variable only the cases of basic.rs run; `full` adds every mode).
//! 4. `ADAM_TEST_NATIVE=bench` (same test) times it per tile against lavapipe: a kernel stays in
//!    the table only when faster. lavapipe runs 8 pixels per instruction, so arithmetic-heavy
//!    kernels gain little; those that read many pixels gain most (lavapipe reads storage one lane
//!    at a time). `per_pixel` already splits a tile into bands of rows over the cores; `vmath` has
//!    exp2, log2, pow and cos the compiler turns into SIMD, for loops over a few pixels.
//!
//! When the WGSL of a kernel in the table changes (its function, one it calls, a constant it
//! reads), the test `wgsl_of_the_rust_kernels_is_unchanged` fails until the Rust follows and the
//! fingerprint is blessed, or the kernel's line is removed (it then runs through lavapipe again).
use crate::{Job, Kernel, NONE, SLOT_U32};
use rayon::prelude::*;

mod blur;
mod bokeh;
mod caustics;
mod channels;
mod color;
mod crop;
mod dfilm;
mod distort;
mod expr;
mod filters;
mod glow;
mod grade;
mod grain;
mod grid;
mod keys;
mod light;
mod matte;
mod merge;
mod mip;
mod ocio;
mod premult;
mod px;
mod ramp;
mod raw;
mod render3d;
mod retime;
mod roto;
mod sharpen;
mod vectorblur;
mod vmath;
mod warp;

/// How a kernel's tiles are computed, one job at a time (the jobs in parallel).
#[derive(Clone, Copy)]
pub(crate) enum Tile {
    /// One output tile per job (`j.out`).
    One(fn(&Job, &Cx, &mut [u32])),
    /// A second output tile per job too, at the slot the second function gives (NONE: none;
    /// never a pad field left at 0 by Job::new, slot 0 is a real tile).
    Two(fn(&Job, &Cx, &mut [u32], Option<&mut [u32]>), fn(&Job) -> u32),
}

/// A kernel computed here.
#[derive(Clone, Copy)]
pub(crate) struct Native {
    /// Its name in the dispatch log.
    pub(crate) label: &'static str,
    /// Its WGSL entry point.
    wgsl: &'static str,
    /// The WGSL it follows (`wgsl_of_the_rust_kernels_is_unchanged`).
    #[allow(dead_code)]
    fingerprint: &'static str,
    tile: Tile,
    /// Whether these jobs can be computed here (the aux data mapped); false: the WGSL kernel runs.
    pub(crate) accepts: fn(&[Job], &[u32]) -> bool,
}

macro_rules! natives {
    ($($kernel:ident: $wgsl:literal $fingerprint:literal $tile:expr $(, if $accepts:expr)?;)*) => {
        /// Every kernel computed here, with what it follows.
        fn all() -> Vec<(Kernel, Native)> {
            use Tile::*;
            vec![$((
                Kernel::$kernel,
                Native {
                    label: concat!($wgsl, " (native)"),
                    wgsl: $wgsl,
                    fingerprint: $fingerprint,
                    tile: $tile,
                    accepts: natives!(@accepts $($accepts)?),
                },
            )),*]
        }
    };
    (@accepts) => { |_, _| true };
    (@accepts $f:expr) => { $f };
}

// kernel: WGSL entry point, fingerprint of the WGSL it follows, tile function [, if accepts]
natives! {
    Blur: "k_blur" "46ccc0d4110ea009" One(blur::blur_tile);
    Glow: "k_glow" "45e580994ce1b44a" One(glow::glow_tile);
    GlowExtract: "k_glow_extract" "5333f07048e39dca" One(glow::glow_extract_tile);
    Mip: "k_mip" "cd655e9f92d82211" One(mip::mip_tile);
    Merge: "k_merge" "a16cb20a66eb3f1d" One(merge::merge_tile);
    Sharpen: "k_sharpen" "a3af1b4f86705ee2" One(sharpen::sharpen_tile);
    Grade: "k_grade" "33fa755c168b23b9" One(grade::grade_tile);
    GradeClassic: "k_ngrade" "79b204db61c6bd9c" One(grade::ngrade_tile);
    Warp: "k_warp" "1f18dc74098f9f12" One(warp::warp_tile);
    Premult: "k_premult" "76684049d20e968f" Two(premult::premult_tile, premult::premult_second);
    Render3D: "k_render3d" "f18bd3d180064d71" Two(render3d::render3d_tile, render3d::render3d_second), if render3d::render3d_accepts;
    Erode: "k_erode" "7b9326e53a677cf5" One(filters::erode_tile);
    MaskEdge: "k_mask_edge" "1f57791329b0cf14" One(filters::mask_edge_tile);
    Median: "k_median" "2a9214f62174a9b9" One(filters::median_tile);
    Bokeh: "k_bokeh" "c147754aa0941d7e" One(bokeh::bokeh_tile), if bokeh::bokeh_accepts;
    BokehDepth: "k_bokeh_depth" "56129f774dd6c59d" One(bokeh::bokeh_depth_tile), if bokeh::bokeh_depth_accepts;
    VectorBlur: "k_vectorblur" "9f4e3bd2e7be27f4" One(vectorblur::vectorblur_tile), if vectorblur::vectorblur_accepts;
    STMap: "k_stmap" "238729f2782c9aa9" One(distort::stmap_tile);
    Lens: "k_lens" "82eef9b78f55f2c4" One(distort::lens_tile), if distort::lens_accepts;
    GridWarp: "k_gridwarp" "c81d00e31e1a1d0b" One(distort::gridwarp_tile);
    Grid: "k_grid" "1afd7e27ed42c85c" One(grid::grid_tile);
    Retime: "k_retime" "dc57fa5a42e82c17" One(retime::retime_tile);
    ColorOp: "k_cop" "c0011f1a62cb9b82" One(color::cop_tile);
    ColorGrade: "k_cgrade" "0e7db44d93bd9d1b" One(color::cgrade_tile);
    Saturation: "k_saturation" "ed650a2af272d756" One(color::saturation_tile);
    HueShift: "k_hueshift" "19d3013f0b54a869" One(color::hueshift_tile);
    Invert: "k_invert" "4f1e09e0148393dd" One(color::invert_tile);
    Clamp: "k_clamp" "18d792358a175199" One(color::clamp_tile);
    Chromatic: "k_chromatic" "f21f08d362c6bb1d" One(color::chromatic_tile);
    Ocio: "k_ocio" "03aac247c53fab1e" One(ocio::ocio_tile);
    LightMix: "k_light_mix" "57cd76e0f6bb1746" Two(light::light_mix_tile, light::light_mix_second);
    Relight: "k_relight" "028d0f59489ab572" One(light::relight_tile);
    LobeLight: "k_lobe_light" "a5004af68dd60848" One(light::lobe_light_tile);
    LobeRebuild: "k_lobe_rebuild" "94a97b1f41e6d610" One(light::lobe_rebuild_tile);
    Grain: "k_grain" "55130af136615c12" One(grain::grain_tile), if grain::grain_accepts;
    DfGauss: "k_df_gauss" "531de95986eaf36d" One(dfilm::df_gauss_tile);
    DfArea: "k_df_area" "180c5b4e3e3924e5" One(dfilm::df_area_tile);
    DfLinup: "k_df_linup" "ad30df44931042cf" One(dfilm::df_linup_tile);
    DfIn: "k_df_in" "2f0d6d451c4eddee" One(dfilm::df_in_tile);
    DfSrc: "k_df_src" "368a3f5fc6a26e46" One(dfilm::df_src_tile);
    DfAdd: "k_df_add" "092963c4ed6d82f9" One(dfilm::df_add_tile);
    DfFilm: "k_df_film" "24bf3565c40dc28d" One(dfilm::df_film_tile);
    DfOut: "k_df_out" "9b7e972968118775" One(dfilm::df_out_tile);
    DfGather: "k_df_gather" "7ddd19f1d85e15cc" One(dfilm::df_gather_tile);
    DfLogy: "k_df_logy" "c51a17514df59129" One(dfilm::df_logy_tile);
    DfFin: "k_df_fin" "24fdb9f63658f0ef" One(dfilm::df_fin_tile);
    DfStain: "k_df_stain" "784ab76d78598e29" One(dfilm::df_stain_tile);
    CausMix: "k_caus_mix" "a360e1e7d1d908a8" One(caustics::caus_mix_tile);
    CausDisp: "k_caus_disp" "9a86dfd7ec6a5780" One(caustics::caus_disp_tile);
    CausRipple: "k_caus_ripple" "a6fdcb53f89daf3e" One(caustics::caus_ripple_tile);
    CausXform: "k_caus_xform" "cafe38a416093552" One(caustics::caus_xform_tile);
    CausFinal: "k_caus_final" "bebac8a2051604ad" One(caustics::caus_final_tile);
    Raw: "k_raw" "46d1cccd814b64a1" One(raw::raw_tile);
    Expression: "k_expr" "33e0d79adf0b268f" One(expr::expr_tile);
    DfFrame: "k_df_frame" "fb284589ec6cfc72" One(dfilm::df_frame_tile);
    Crop: "k_crop" "504c8d9e9e2be863" One(crop::crop_tile);
    Fill: "k_fill" "93eb3ca2e7bd23a0" One(crop::fill_tile);
    ToHalf: "k_tohalf" "925d04d141253c9c" One(crop::tohalf_tile);
    Roto: "k_roto" "bd27d42da6f0f900" One(roto::roto_tile);
    RotoPaint: "k_rpaint" "63857935d74db5e2" One(roto::rpaint_tile);
    Mask: "k_mask" "59a1b4da800ae4a7" One(roto::mask_tile);
    MaskCombine: "k_mask_combine" "c39ebc4c6f40579c" One(roto::mask_combine_tile);
    Crypto: "k_crypto" "77dafb2295eb6084" One(roto::crypto_tile);
    ChanMask: "k_chan_mask" "414856c9937626fd" One(channels::chan_mask_tile);
    HardShuffle: "k_hshuffle" "df52f6f02c618901" Two(channels::hshuffle_tile, channels::hshuffle_second);
    MergeLayer: "k_merge_layer" "6360f00d8c28dcfb" Two(channels::merge_layer_tile, channels::merge_layer_second);
    Dissolve: "k_dissolve" "bada49916a044d2d" One(channels::dissolve_tile);
    Keyer: "k_keyer" "0d66f3decc0cdbbf" One(keys::keyer_tile);
    ChromaKey: "k_chromakey" "b8433313c02f7d7e" One(keys::chromakey_tile);
    Ramp: "k_ramp" "f1d52d86aecf0286" One(ramp::ramp_tile);
    RampP: "k_rampp" "b8d5b6161decd32e" One(ramp::rampp_tile);
    DataMask: "k_datamask" "caed7538c3761b86" One(ramp::datamask_tile);
    Matte: "k_matte" "03385fc9f6c54c69" One(matte::matte_tile);
}

/// The engine's table, by kernel number: the kernels computed here, except those `skip` names
/// (WGSL entry points).
pub(crate) fn table(skip: &[&str]) -> Vec<Option<Native>> {
    let mut t = vec![None; crate::KERNELS.len()];
    for (k, n) in all() {
        if !skip.contains(&n.wgsl) {
            t[k as usize] = Some(n);
        }
    }
    t
}

/// The dispatch-log names of the kernels computed here (the parity test checks that each runs).
pub fn labels() -> Vec<&'static str> {
    all().into_iter().map(|(_, n)| n.label).collect()
}

/// What a tile function reads: the pool's input tiles, the aux data and the mesh buffer (`geo`
/// of kernels.wgsl: meshes, optical flow).
pub(crate) struct Cx<'a> {
    mem: &'a PoolMem,
    pub(crate) aux: &'a [u32],
    pub(crate) geo: &'a [u32],
}

impl<'a> Cx<'a> {
    /// An input tile; None for NONE, a slot outside the pool or a tile this dispatch writes.
    #[inline]
    pub(crate) fn tile(&self, slot: u32) -> Option<&'a [u32]> {
        self.mem.tile(slot)
    }
}

/// The pool buffers' memory, mapped for one dispatch: the jobs' output tiles are written through
/// `outputs`, every other tile read through `tile`.
pub(crate) struct PoolMem {
    bases: Vec<*mut u32>,
    slots_per: u32,
    is_out: Vec<bool>,
    outputs_given: std::sync::atomic::AtomicBool,
}

// SAFETY: the output tiles are handed out once each (`outputs`) and `tile` never returns one, so
// the threads share read-only tiles and own disjoint output tiles
unsafe impl Sync for PoolMem {}

impl PoolMem {
    /// None when two jobs write the same tile or an output slot is outside the pool.
    ///
    /// # Safety
    /// Each of `bases` points to `slots_per` tiles of memory valid for reads and writes, and
    /// nothing else accesses it while the PoolMem lives.
    pub(crate) unsafe fn new(bases: Vec<*mut u32>, slots_per: u32, jobs: &[Job], native: &Native) -> Option<Self> {
        let mut is_out = vec![false; bases.len() * slots_per as usize];
        for j in jobs {
            for slot in out_slots(j, native) {
                let o = is_out.get_mut(slot as usize)?;
                if *o {
                    return None;
                }
                *o = true;
            }
        }
        Some(Self { bases, slots_per, is_out, outputs_given: false.into() })
    }

    fn ptr(&self, slot: u32) -> *mut u32 {
        // SAFETY: slot < bases.len() × slots_per (checked by the callers), inside its buffer
        unsafe { self.bases[(slot / self.slots_per) as usize].add((slot % self.slots_per) as usize * SLOT_U32 as usize) }
    }

    /// A tile the kernels read; None for NONE, a slot outside the pool or an output tile.
    fn tile(&self, slot: u32) -> Option<&[u32]> {
        if slot == NONE || self.is_out.get(slot as usize).is_none_or(|&o| o) {
            return None;
        }
        // SAFETY: an input tile: never written during the dispatch (see Sync)
        Some(unsafe { std::slice::from_raw_parts(self.ptr(slot), SLOT_U32 as usize) })
    }

    /// Each job's output tiles, in the jobs' order (distinct: checked by `new`); once per PoolMem.
    // mutable tiles from &self: each handed out once (the assert), never returned by `tile`
    #[allow(clippy::type_complexity, clippy::mut_from_ref)]
    fn outputs(&self, jobs: &[Job], native: &Native) -> Vec<(&mut [u32], Option<&mut [u32]>)> {
        assert!(!self.outputs_given.swap(true, std::sync::atomic::Ordering::Relaxed), "output tiles handed out twice");
        // SAFETY: distinct slots inside the pool (checked by `new`), handed out once, never
        // returned by `tile`
        let tile = |slot: u32| unsafe { std::slice::from_raw_parts_mut(self.ptr(slot), SLOT_U32 as usize) };
        jobs.iter()
            .map(|j| {
                let second = match native.tile {
                    Tile::Two(_, slot) => Some(slot(j)).filter(|&s| s != NONE).map(tile),
                    Tile::One(_) => None,
                };
                (tile(j.out), second)
            })
            .collect()
    }
}

/// The tiles job `j` writes.
fn out_slots(j: &Job, native: &Native) -> impl Iterator<Item = u32> {
    let second = match native.tile {
        Tile::Two(_, slot) => slot(j),
        Tile::One(_) => NONE,
    };
    [j.out, second].into_iter().filter(|&s| s != NONE)
}

/// Runs `native` over `jobs`, the tiles in parallel.
pub(crate) fn run(native: &Native, jobs: &[Job], mem: &PoolMem, aux: &[u32], geo: &[u32]) {
    let cx = Cx { mem, aux, geo };
    let outs = mem.outputs(jobs, native);
    match native.tile {
        Tile::One(f) => jobs.par_iter().zip(outs).for_each(|(j, (o, _))| f(j, &cx, o)),
        Tile::Two(f, _) => jobs.par_iter().zip(outs).for_each(|(j, (o, o2))| f(j, &cx, o, o2)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

    /// The engine's WGSL, as Engine::new assembles it.
    fn wgsl() -> String {
        [include_str!("../color_ops.wgsl"), include_str!("../kernels.wgsl"), include_str!("../lightmix.wgsl")].concat()
    }

    /// Without comments, every run of blanks one space: edits to comments or layout keep the
    /// fingerprint.
    fn normalized(s: &str) -> String {
        let code: Vec<&str> = s.lines().map(|l| l.split("//").next().unwrap_or("")).collect();
        code.join(" ").split_whitespace().collect::<Vec<_>>().join(" ")
    }

    /// The module-scope items of the WGSL by name (functions, constants, structs, variables),
    /// each with its text.
    fn items(src: &str) -> BTreeMap<String, String> {
        let mut out = BTreeMap::new();
        let mut depth = 0i32;
        let mut text: Option<(String, String)> = None;
        for line in src.lines() {
            let code = line.split("//").next().unwrap_or("");
            if depth == 0 && text.is_none() {
                // past the attributes (`@group(0) @binding(9) var<storage, read> aux…`)
                let mut t = code.trim_start();
                while let Some(rest) = t.strip_prefix('@') {
                    let word = rest.find(|c: char| !(c.is_alphanumeric() || c == '_')).unwrap_or(rest.len());
                    let rest = &rest[word..];
                    t = match rest.strip_prefix('(') {
                        Some(args) => args.find(')').map_or("", |p| &args[p + 1..]),
                        None => rest,
                    }
                    .trim_start();
                }
                let kw = ["fn ", "const ", "struct ", "var<", "var ", "override "].into_iter().find(|k| t.starts_with(k));
                if let Some(kw) = kw {
                    let after = if kw == "var<" { &t[t.find('>').map_or(t.len(), |p| p + 1)..] } else { &t[kw.len()..] };
                    let name: String = after.trim_start().chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
                    text = Some((name, String::new()));
                }
            }
            if let Some((_, t)) = text.as_mut() {
                t.push_str(line);
                t.push('\n');
            }
            depth += code.matches('{').count() as i32 - code.matches('}').count() as i32;
            // an item ends at depth 0: after its body's closing brace, or at its semicolon
            if depth == 0 && text.as_ref().is_some_and(|(_, t)| t.contains('}') || code.trim_end().ends_with(';')) {
                let (name, t) = text.take().unwrap();
                out.insert(name, t);
            }
        }
        out
    }

    /// The items `entry` uses, itself included, by name (what its result depends on).
    fn closure<'a>(items: &'a BTreeMap<String, String>, entry: &str) -> BTreeSet<&'a str> {
        let mut seen = BTreeSet::new();
        let mut todo = vec![entry.to_string()];
        while let Some(n) = todo.pop() {
            let Some((name, text)) = items.get_key_value(n.as_str()) else { continue };
            if !seen.insert(name.as_str()) {
                continue;
            }
            for word in normalized(text).split(|c: char| !(c.is_alphanumeric() || c == '_')) {
                if items.contains_key(word) && !seen.contains(word) {
                    todo.push(word.to_string());
                }
            }
        }
        seen
    }

    fn fingerprint(items: &BTreeMap<String, String>, entry: &str) -> String {
        let mut h = blake3::Hasher::new();
        for name in closure(items, entry) {
            h.update(normalized(&items[name]).as_bytes());
            h.update(b"\n");
        }
        h.finalize().to_hex()[..16].to_string()
    }

    #[test]
    fn the_table_names_the_kernels_entry_points() {
        for (k, n) in all() {
            assert_eq!(n.wgsl, crate::KERNELS[k as usize], "natives!: {} is not the entry point of its kernel", n.wgsl);
        }
        let t = table(&["k_blur"]);
        assert!(t[Kernel::Blur as usize].is_none() && t[Kernel::Warp as usize].is_some());
    }

    #[test]
    fn the_wgsl_items_are_found() {
        let all = items(&wgsl());
        for k in crate::KERNELS {
            assert!(all.contains_key(k), "{k}");
        }
        let blur = closure(&all, "k_blur");
        assert!(["sample_nb", "TILE", "jobs", "Job", "pool0"].iter().all(|i| blur.contains(i)), "{blur:?}");
        // a comment or the layout changes nothing, the code does
        let a = items("fn f() {\n  return g(1);\n}\nfn g(x: i32) -> i32 { return x; }\n");
        let b = items("fn f() { // f\n    return g(1);\n}\n// g\nfn g(x: i32) -> i32 {\n    return x;\n}\n");
        let c = items("fn f() {\n  return g(1);\n}\nfn g(x: i32) -> i32 { return x + 1; }\n");
        assert_eq!(fingerprint(&a, "f"), fingerprint(&b, "f"));
        assert_ne!(fingerprint(&a, "f"), fingerprint(&c, "f"));
    }

    /// A Rust kernel follows its WGSL: when that changes (the kernel, a function it calls, a
    /// constant), the Rust must change with it. `ADAM_BLESS=1` writes the new fingerprints into
    /// this file, once the Rust follows and the parity test passes.
    #[test]
    fn wgsl_of_the_rust_kernels_is_unchanged() {
        let items = items(&wgsl());
        let mut stale = Vec::new();
        for (_, n) in all() {
            assert!(items.contains_key(n.wgsl), "{} is not in the WGSL", n.wgsl);
            let now = fingerprint(&items, n.wgsl);
            if now != n.fingerprint {
                let uses: Vec<&str> = closure(&items, n.wgsl).into_iter().collect();
                stale.push((n.wgsl, n.fingerprint, now, uses.join(", ")));
            }
        }
        if stale.is_empty() {
            return;
        }
        if std::env::var_os("ADAM_BLESS").is_some() {
            let path = concat!(env!("CARGO_MANIFEST_DIR"), "/src/native_cpu/mod.rs");
            let mut src = std::fs::read_to_string(path).unwrap();
            for (wgsl, old, now, _) in &stale {
                let from = format!("\"{wgsl}\" \"{old}\" ");
                assert_eq!(src.matches(&from).count(), 1, "the line of {wgsl} in natives!");
                src = src.replace(&from, &format!("\"{wgsl}\" \"{now}\" "));
            }
            std::fs::write(path, src).unwrap();
            return;
        }
        let list: Vec<String> = stale.iter().map(|(w, old, now, uses)| format!("  {w}: {old:?} -> {now:?} (it uses {uses})")).collect();
        panic!(
            "the WGSL of kernels computed in Rust on the processor changed:\n{}\nBring their Rust (adam-engine/src/native_cpu/) in line, check it with \
             `cargo test -p adam-render --test native_cpu`, then `ADAM_BLESS=1 cargo test -p adam-engine native_cpu`; or remove their line from \
             natives! (they then run through lavapipe).",
            list.join("\n")
        );
    }
}
