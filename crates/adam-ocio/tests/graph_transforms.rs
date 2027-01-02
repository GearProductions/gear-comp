//! The OCIO node's transforms: the GPU plan (`plan::build`, computed here on the CPU exactly
//! as the kernel computes it) against OCIO's exact CPU processor, on HDR colours.
//!
//! Colour space tests need the ACES CG config: `GEAR_COMP_TEST_OCIO`, a `data/ocio/config.ocio`
//! beside one of the test executable's parent folders (the build folder after setup_dev.ps1),
//! or Gear Comp's usual config if it is an ACES one. Without one they print a note and pass.

use adam_ocio::ops::{self, Interp, Spec};
use adam_ocio::plan::{self, Plan};

fn config() -> Option<String> {
    if let Some(p) = std::env::var("GEAR_COMP_TEST_OCIO").ok().filter(|p| std::path::Path::new(p).is_file()) {
        return Some(p);
    }
    let exe = std::env::current_exe().ok()?;
    if let Some(p) = exe.ancestors().map(|a| a.join("data/ocio/config.ocio")).find(|p| p.is_file()) {
        return Some(p.to_string_lossy().replace('\\', "/"));
    }
    adam_ocio::find_config(None).filter(|p| std::path::Path::new(p).is_file() && ops::config_info(p).is_ok_and(|i| i.canonical("ACES2065-1").is_some()))
}

macro_rules! need_config {
    () => {
        match config() {
            Some(c) => c,
            None => {
                eprintln!("no OCIO config found: test skipped");
                return;
            }
        }
    };
}

fn cs(src: &str, dst: &str) -> Spec {
    Spec::ColorSpace { src: src.into(), dst: dst.into() }
}

/// HDR colours: random over ±2 and over 2^−10…2^12 (both signs), plus greys and primaries.
fn samples(n: usize) -> Vec<[f32; 3]> {
    let mut s = 0x2545_f491_4f6c_dd1du64;
    let mut unit = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / (1u64 << 24) as f32
    };
    let mut v = vec![[0.18; 3], [1.0; 3], [0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [100.0; 3]];
    while v.len() < n {
        let mut c = [0f32; 3];
        for x in &mut c {
            let k = unit();
            let u = unit();
            *x = if k < 0.2 {
                u * 4.0 - 2.0
            } else if k < 0.9 {
                (u * 22.0 - 10.0).exp2()
            } else {
                -(u * 12.0 - 12.0).exp2()
            };
        }
        v.push(c);
    }
    v
}

fn exact(config: Option<&str>, spec: &Spec, px: &[[f32; 3]]) -> Vec<[f32; 3]> {
    let mut buf: Vec<f32> = px.iter().flat_map(|p| [p[0], p[1], p[2], 1.0]).collect();
    ops::apply_parallel(config, spec, &mut buf).unwrap();
    buf.as_chunks::<4>().0.iter().map(|p| [p[0], p[1], p[2]]).collect()
}

/// Largest error of the plan against OCIO in log2 space: |slog(plan) − slog(OCIO)|, i.e. in
/// stops for |values| above 1/4096, of either sign (`relative`: false) — unless it is smaller
/// relative to the colour's largest component (a tiny component left by a matrix next to large
/// ones is only as exact, in absolute terms, as those) —, or only relative to the colour's
/// largest component (`relative`: true, for 3D LUTs whose interpolation mixes the channels).
fn worst(plan: &Plan, px: &[[f32; 3]], want: &[[f32; 3]], relative: bool) -> f32 {
    let mut w = 0f32;
    let mut at = String::new();
    for (x, y) in px.iter().zip(want) {
        // beyond half floats (an ACEScct code of 100…): nothing a tile can hold
        if y.iter().any(|v| v.is_nan() || v.abs() > 65504.0) {
            continue;
        }
        let g = plan.apply(*x);
        let big = y.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
        for c in 0..3 {
            let rel = (g[c] - y[c]).abs() / big;
            let e = if relative { rel } else { (plan::slog(g[c]) - plan::slog(y[c])).abs().min(rel) };
            if e > w {
                w = e;
                at = format!("{x:?} → plan {g:?}, OCIO {y:?}");
            }
        }
    }
    println!("  worst at {at}");
    w
}

#[test]
fn config_lists_spaces_roles_and_families() {
    let cfg = need_config!();
    let info = ops::config_info(&cfg).unwrap();
    assert!(info.colorspaces.len() >= 10, "{} colour spaces", info.colorspaces.len());
    assert_eq!(info.role("scene_linear"), Some("ACEScg"));
    assert_eq!(info.canonical("scene_linear"), Some("ACEScg"));
    let acescg = info.colorspaces.iter().find(|c| c.name == "ACEScg").unwrap();
    assert!(acescg.linear && !acescg.is_data && !acescg.display);
    assert!(info.colorspaces.iter().any(|c| c.is_data), "Raw is data");
    let fams = info.by_family();
    assert!(fams.len() >= 2, "families: {:?}", fams.iter().map(|f| &f.0).collect::<Vec<_>>());
    assert_eq!(fams.iter().map(|f| f.1.len()).sum::<usize>(), info.colorspaces.len());
    println!("{} colour spaces, families {:?}, looks {:?}", info.colorspaces.len(), fams.iter().map(|f| f.0.as_str()).collect::<Vec<_>>(), info.looks);
}

#[test]
fn identity_and_exact_matrix() {
    let cfg = need_config!();
    let c = Some(cfg.as_str());
    assert!(plan::build(c, &cs("ACEScg", "ACEScg"), false).unwrap().is_identity());
    assert!(ops::is_no_op(c, &cs("ACEScg", "scene_linear")).unwrap());
    let px = samples(20000);
    for dst in ["ACES2065-1", "Linear Rec.709 (sRGB)", "Linear Rec.2020", "Linear P3-D65"] {
        let spec = cs("ACEScg", dst);
        let p = plan::build(c, &spec, false).unwrap();
        assert_eq!(p.describe(), "exact matrix", "{dst}");
        let want = exact(c, &spec, &px);
        // relative error of an f32 matrix product
        for (x, y) in px.iter().zip(&want) {
            let g = p.apply(*x);
            let scale = 1.0 + x.iter().map(|v| v.abs()).sum::<f32>();
            for k in 0..3 {
                assert!((g[k] - y[k]).abs() <= 1e-5 * scale, "{dst}: {x:?} → {g:?} / {y:?}");
            }
        }
    }
}

#[test]
fn curves_and_matrix_stay_exact_to_1e3_stops() {
    let cfg = need_config!();
    let c = Some(cfg.as_str());
    let px = samples(20000);
    for (src, dst) in [("ACEScg", "sRGB Encoded Rec.709 (sRGB)"), ("ACEScg", "ACEScct"), ("ACEScct", "ACEScg"), ("ACEScg", "Gamma 2.2 Encoded AdobeRGB"), ("sRGB Encoded Rec.709 (sRGB)", "ACEScg")] {
        let spec = cs(src, dst);
        let p = plan::build(c, &spec, false).unwrap();
        assert!(p.lut.is_none(), "{src} → {dst}: {}", p.describe());
        let want = exact(c, &spec, &px);
        let w = worst(&p, &px, &want, false);
        println!("{src} → {dst}: {} — worst {w:.2e} stops", p.describe());
        assert!(w < 1e-3, "{src} → {dst}: worst {w}");
    }
}

#[test]
fn sampled_lut_accuracy() {
    let cfg = need_config!();
    let c = Some(cfg.as_str());
    // the whole transform forced into one sampled 3D LUT (scene-linear range of the table)
    let px: Vec<[f32; 3]> = samples(20000).into_iter().filter(|p| p.iter().all(|v| (-0.06..1000.0).contains(v))).collect();
    let spec = cs("ACEScg", "ACES2065-1");
    let p = plan::build(c, &spec, true).unwrap();
    let want = exact(c, &spec, &px);
    // (the GPU never does this for a matrix: it takes the exact matrix path; this measures the
    // sampled table alone. A 3D table mixes the channels: a tiny component next to large ones is
    // only as exact as those, hence an error relative to the colour's largest component.)
    let r = worst(&p, &px, &want, true);
    println!("ACEScg → ACES2065-1 as a {}³ LUT: worst {r:.2e} of the largest component", plan::LUT_N);
    assert!(r < 5e-2, "{r}");
    let grey: Vec<[f32; 3]> = (0..200).map(|k| [((k as f32) / 10.0 - 10.0).exp2(); 3]).collect();
    let w = worst(&p, &grey, &exact(c, &spec, &grey), false);
    println!("  greys 2^-10…2^10: worst {w:.2e} stops");
    assert!(w < 1e-3, "{w}");
    // a display transform (ACES 2.0 output, crosstalk and tone mapping): a sampled 3D LUT,
    // display codes 0..1
    let spec = Spec::DisplayView { src: "ACEScg".into(), display: "sRGB - Display".into(), view: "ACES 2.0 - SDR 100 nits (Rec.709)".into(), inverse: false };
    let p = plan::build(c, &spec, false).unwrap();
    println!("ACEScg → sRGB - Display / ACES 2.0 SDR: OCIO ops {:?} → {}", plan::op_list(c, &spec).unwrap(), p.describe());
    assert!(p.lut.is_some(), "{}", p.describe());
    // code value errors: (worst, 99th percentile)
    let errs = |px: &[[f32; 3]]| {
        let want = exact(c, &spec, px);
        let mut e: Vec<f32> = px.iter().zip(&want).flat_map(|(x, y)| {
            let g = p.apply(*x);
            (0..3).map(move |k| (g[k] - y[k]).abs())
        }).collect();
        e.sort_by(f32::total_cmp);
        (e[e.len() - 1], e[e.len() * 99 / 100])
    };
    // greys and natural colours (each channel 5 % to 100 % of the largest, 2^-8 to 2^6)
    let mut s = 0x1234_5678_9abc_def1u64;
    let mut unit = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / (1u64 << 24) as f32
    };
    let natural: Vec<[f32; 3]> = (0..20000)
        .map(|_| {
            let m = (unit() * 14.0 - 8.0).exp2();
            [m * (0.05 + 0.95 * unit()), m * (0.05 + 0.95 * unit()), m * (0.05 + 0.95 * unit())]
        })
        .collect();
    // (the worst ones: bright cyans whose red ACES 2.0 bends hard at the display's gamut edge)
    let (w, p99) = errs(&natural);
    println!("  natural colours: worst {w:.2e}, 99 % below {p99:.2e} (code values)");
    assert!(w < 0.1 && p99 < 5e-3, "{w} {p99}");
    // (between two diagonal nodes the tone curve is interpolated linearly: below a 10-bit step)
    let (w, _) = errs(&grey);
    println!("  greys: worst {w:.2e}");
    assert!(w < 1e-3, "{w}");
    // extreme colours (a channel at 0 next to bright ones, the gamut edge where ACES 2.0 bends
    // hardest): reported, the known limit of a sampled table
    let (w, p99) = errs(&px);
    println!("  HDR test colours incl. gamut edges: worst {w:.2e}, 99 % below {p99:.2e}");
}

/// The inverse of a view reads display code values: its table spans [0, 1] (a log domain
/// would spend most of its nodes below what a display encodes), and display values come back
/// to scene values as closely as the forward table takes them there.
#[test]
fn inverse_view_samples_display_values() {
    let cfg = need_config!();
    let c = Some(cfg.as_str());
    let view = |inverse| Spec::DisplayView { src: "ACEScg".into(), display: "sRGB - Display".into(), view: "ACES 2.0 - SDR 100 nits (Rec.709)".into(), inverse };
    let p = plan::build(c, &view(true), false).unwrap();
    println!("inverse view: {}", p.describe());
    let lut = p.lut.as_ref().expect("a 3D table");
    assert_eq!(lut.shaper, plan::Shaper::Uniform { lo: 0.0, hi: 1.0 });
    // display values of natural colours (2^-8 to 2^4), taken back to the scene by the table,
    // then viewed again exactly: the code values must come back (near white the inverse is
    // steep, so scene errors there say little; what the eye gets back is what counts)
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut unit = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / (1u64 << 24) as f32
    };
    let scene: Vec<[f32; 3]> = (0..20000)
        .map(|_| {
            let m = (unit() * 12.0 - 8.0).exp2();
            [m * (0.05 + 0.95 * unit()), m * (0.05 + 0.95 * unit()), m * (0.05 + 0.95 * unit())]
        })
        .collect();
    let disp = exact(c, &view(false), &scene);
    let back: Vec<[f32; 3]> = disp.iter().map(|d| p.apply(*d)).collect();
    let again = exact(c, &view(false), &back);
    let mut e: Vec<f32> = disp.iter().zip(&again).map(|(d, a)| (0..3).map(|k| (d[k] - a[k]).abs()).fold(0f32, f32::max)).collect();
    e.sort_by(f32::total_cmp);
    let (med, p99, w) = (e[e.len() / 2], e[e.len() * 99 / 100], e[e.len() - 1]);
    println!("  display → scene → display: median {med:.2e}, 99 % below {p99:.2e}, worst {w:.2e} (code values)");
    assert!(med < 1e-3 && p99 < 1e-2, "{med} {p99}");
}

fn tmp_dir(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("adam_ocio_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A 3D .cube of size `n` for `f` (red fastest, as the format wants).
fn write_cube(path: &std::path::Path, n: usize, f: impl Fn([f32; 3]) -> [f32; 3]) {
    let mut s = format!("TITLE \"adam test\"\nLUT_3D_SIZE {n}\n");
    for b in 0..n {
        for g in 0..n {
            for r in 0..n {
                let x = [r, g, b].map(|i| i as f32 / (n - 1) as f32);
                let y = f(x);
                s += &format!("{:.7} {:.7} {:.7}\n", y[0], y[1], y[2]);
            }
        }
    }
    std::fs::write(path, s).unwrap();
}

#[test]
fn cube_files_give_the_expected_result() {
    let dir = tmp_dir("cube");
    // 1D cube: gain 0.5 on [0, 1]
    let one = dir.join("half.cube");
    let mut s = String::from("LUT_1D_SIZE 5\n");
    for i in 0..5 {
        let v = i as f32 / 4.0 * 0.5;
        s += &format!("{v} {v} {v}\n");
    }
    std::fs::write(&one, s).unwrap();
    let spec = Spec::File { path: one.to_string_lossy().into(), cccid: String::new(), interp: Interp::Default, inverse: false };
    let p = plan::build(None, &spec, false).unwrap();
    // (at the clamp of the LUT's domain, x = 1, the curve's kink is rounded over one node:
    // below a half-float step)
    for x in [0.0f32, 0.1, 0.5, 0.8, 1.0, 1.5] {
        let g = p.apply([x, x, x]);
        let e = x.min(1.0) * 0.5;
        assert!((g[0] - e).abs() <= 5e-4 * e + 1e-7, "1D cube {x} → {g:?}");
    }
    // 3D cube with crosstalk: its own data is used (file data, no resampling)
    let three = dir.join("mix.cube");
    let f = |c: [f32; 3]| [0.6 * c[0] + 0.4 * c[1] * c[1], c[1] * c[2], 0.25 + 0.5 * c[2] * c[0]];
    write_cube(&three, 17, f);
    for interp in [Interp::Default, Interp::Tetrahedral] {
        let spec = Spec::File { path: three.to_string_lossy().into(), cccid: String::new(), interp, inverse: false };
        let p = plan::build(None, &spec, false).unwrap();
        let lut = p.lut.as_ref().expect("3D LUT stage");
        assert!(!lut.slog_out && lut.n == 17 && lut.tetra == (interp == Interp::Tetrahedral), "{}", p.describe());
        let px: Vec<[f32; 3]> = samples(5000).into_iter().map(|c| c.map(|v| v.abs().fract())).chain([[0.0; 3], [1.0; 3], [1.5, -0.2, 0.5]]).collect();
        let want = exact(None, &spec, &px);
        for (x, y) in px.iter().zip(&want) {
            let g = p.apply(*x);
            for k in 0..3 {
                assert!((g[k] - y[k]).abs() < 2e-6, "{interp:?} {x:?}: {g:?} / OCIO {y:?}");
            }
        }
        // on the grid, the function itself
        let g = p.apply([0.5, 0.25, 0.75]);
        let e = f([0.5, 0.25, 0.75]);
        assert!((0..3).all(|k| (g[k] - e[k]).abs() < 1e-4), "{g:?} / {e:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn missing_lut_file_is_an_error() {
    let spec = Spec::File { path: "nowhere/none.cube".into(), cccid: String::new(), interp: Interp::Default, inverse: false };
    let e = plan::build(None, &spec, false).unwrap_err().to_string();
    assert!(e.contains("not found"), "{e}");
    let spec = Spec::File { path: String::new(), cccid: String::new(), interp: Interp::Default, inverse: false };
    assert!(plan::build(None, &spec, false).is_err());
}

/// ASC CDL without clamping: v = x × slope + offset, v^power where v > 0, then saturation
/// around Rec.709 luma.
fn cdl_ref(x: [f32; 3], slope: [f64; 3], offset: [f64; 3], power: [f64; 3], sat: f64) -> [f32; 3] {
    let v: Vec<f64> = (0..3)
        .map(|k| {
            let v = x[k] as f64 * slope[k] + offset[k];
            if v > 0.0 {
                v.powf(power[k])
            } else {
                v
            }
        })
        .collect();
    let l = 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2];
    [0, 1, 2].map(|k| (l + sat * (v[k] - l)) as f32)
}

#[test]
fn cdl_known_values_both_directions() {
    let (slope, offset, power, sat) = ([1.2, 1.0, 0.8], [0.01, 0.0, -0.02], [1.1, 1.0, 0.9], 0.8);
    let fwd = Spec::Cdl { slope, offset, power, sat, inverse: false };
    let p = plan::build(None, &fwd, false).unwrap();
    assert!(p.lut.is_none(), "CDL: {}", p.describe());
    let px: Vec<[f32; 3]> = samples(5000).into_iter().filter(|c| c.iter().all(|v| v.abs() < 64.0)).collect();
    let want = exact(None, &fwd, &px);
    for (x, y) in px.iter().zip(&want) {
        let r = cdl_ref(*x, slope, offset, power, sat);
        let g = p.apply(*x);
        for k in 0..3 {
            let tol = 1e-4 * (1.0 + r[k].abs());
            assert!((y[k] - r[k]).abs() < tol, "OCIO {x:?}: {y:?} / formula {r:?}");
            assert!((g[k] - r[k]).abs() < 2e-3 * (1.0 + r[k].abs()), "plan {x:?}: {g:?} / formula {r:?}");
        }
    }
    // known value: 0.18 grey
    let g = p.apply([0.18; 3]);
    let r = cdl_ref([0.18; 3], slope, offset, power, sat);
    assert!((0..3).all(|k| (g[k] - r[k]).abs() < 1e-5), "{g:?} / {r:?}");
    // inverse undoes forward
    let inv = plan::build(None, &Spec::Cdl { slope, offset, power, sat, inverse: true }, false).unwrap();
    for x in [[0.18f32, 0.18, 0.18], [0.5, 0.2, 0.9], [2.0, 4.0, 1.0]] {
        let back = inv.apply(cdl_ref(x, slope, offset, power, sat));
        assert!((0..3).all(|k| (back[k] - x[k]).abs() < 1e-3 * (1.0 + x[k].abs())), "{x:?} → {back:?}");
    }
    // identity values: no stage at all
    assert!(plan::build(None, &Spec::Cdl { slope: [1.0; 3], offset: [0.0; 3], power: [1.0; 3], sat: 1.0, inverse: false }, false).unwrap().is_identity());
    // slope and offset only: an exact matrix
    assert_eq!(plan::build(None, &Spec::Cdl { slope: [2.0; 3], offset: [0.1; 3], power: [1.0; 3], sat: 0.5, inverse: false }, false).unwrap().describe(), "exact matrix");
}

#[test]
fn cdl_files_read_and_applied() {
    let dir = tmp_dir("cdl");
    let cc = dir.join("grade.cc");
    std::fs::write(
        &cc,
        "<ColorCorrection id=\"shot1\">\n<SOPNode>\n<Slope>1.2 1.0 0.8</Slope>\n<Offset>0.01 0.0 -0.02</Offset>\n<Power>1.1 1.0 0.9</Power>\n</SOPNode>\n<SatNode>\n<Saturation>0.8</Saturation>\n</SatNode>\n</ColorCorrection>\n",
    )
    .unwrap();
    let (s, o, p, sat) = ops::read_cdl(&cc.to_string_lossy(), "").unwrap();
    assert_eq!((s, o, p, sat), ([1.2, 1.0, 0.8], [0.01, 0.0, -0.02], [1.1, 1.0, 0.9], 0.8));
    // the file through a FileTransform: the same as the CDL values (the CDL op is split into
    // curves + saturation matrix, no 3D LUT)
    let file = Spec::File { path: cc.to_string_lossy().into(), cccid: String::new(), interp: Interp::Default, inverse: false };
    let pf = plan::build(None, &file, false).unwrap();
    assert!(pf.lut.is_none(), "{}", pf.describe());
    for x in [[0.18f32, 0.18, 0.18], [0.9, 0.3, 0.05], [2.0, 0.5, 4.0]] {
        let a = pf.apply(x);
        let b = cdl_ref(x, s, o, p, sat);
        assert!((0..3).all(|k| (a[k] - b[k]).abs() < 1e-3 * (1.0 + b[k].abs())), "{x:?}: {a:?} / {b:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn nonlinear_write_keeps_alpha_across_chunks() {
    let cfg = "ocio://cg-config-v4.0.0_aces-v2.0_ocio-v2.5";
    let dst = "sRGB Encoded Rec.709 (sRGB)";
    let alpha = [1.0, 0.0, 0.125, -0.0, -0.75, f32::from_bits(1), f32::INFINITY, f32::from_bits(0x7fc0_1234)];
    let mut image: Vec<_> = (0..17_003).flat_map(|i| [0.18, 0.625, 0.0, alpha[i % alpha.len()]]).collect();
    let mut reference = image.clone();
    let saved: Vec<_> = image.as_chunks::<4>().0.iter().map(|p| p[3]).collect();
    for p in reference.as_chunks_mut::<4>().0 {
        let a = p[3];
        if a > 0.0 {
            for c in &mut p[..3] {
                *c /= a;
            }
        }
    }
    ops::apply_parallel(Some(cfg), &cs(&ops::scene_linear(cfg), dst), &mut reference).unwrap();
    for (p, a) in reference.as_chunks_mut::<4>().0.iter_mut().zip(saved) {
        if a > 0.0 {
            for c in &mut p[..3] {
                *c *= a;
            }
        }
        p[3] = a;
    }
    ops::scene_to_space_premult(cfg, dst, &mut image).unwrap();
    for (i, (actual, expected)) in image.iter().zip(reference).enumerate() {
        assert_eq!(actual.to_bits(), expected.to_bits(), "component {i}");
    }
}

#[test]
fn write_output_space_unpremultiplies() {
    let cfg = need_config!();
    // premultiplied half-transparent grey, an opaque colour, an empty pixel
    let mut img = vec![0.09, 0.09, 0.09, 0.5, 0.18, 0.5, 1.2, 1.0, 0.0, 0.0, 0.0, 0.0];
    ops::scene_to_space_premult(&cfg, "sRGB Encoded Rec.709 (sRGB)", &mut img).unwrap();
    let mut straight = vec![0.18, 0.18, 0.18, 1.0, 0.18, 0.5, 1.2, 1.0];
    ops::apply_parallel(Some(&cfg), &cs("ACEScg", "sRGB Encoded Rec.709 (sRGB)"), &mut straight).unwrap();
    for k in 0..3 {
        assert!((img[k] - straight[k] * 0.5).abs() < 1e-6, "{img:?} / {straight:?}");
        assert!((img[4 + k] - straight[4 + k]).abs() < 1e-6);
    }
    assert_eq!(img[3], 0.5);
    assert_eq!(&img[8..], &[0.0, 0.0, 0.0, 0.0]);
    assert!(ops::scene_to_space_premult(&cfg, "No Such Space", &mut img).is_err());
}
