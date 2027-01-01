//! OFX node on the graphics card (skipped without one): the test plug-ins (crate
//! adam-ofx-testplugin) rendered by `gear-comp-ofx-host` through the engine, against the expected
//! pixels: a filter at full resolution and at a proxy level, a General-context plug-in with an
//! extra input of another size (laid at the bottom left) and an alpha mask, a plug-in missing
//! from the computer, a crash during a render (the input passes through with the reason, the
//! next change renders again).

use adam_core::{level_size, tile_grid, TileCoord, TILE};
use adam_engine::vectorblur::vb_raw;
use adam_engine::{Engine, NodeKind, OfxParams, OfxValue, Source, RGBA};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

fn engine() -> Option<Engine> {
    adam_render::headless_engine(256).ok().map(|(e, _, _)| e)
}

/// The host program and the test plug-in, built once in a folder of their own (the outer
/// build's is locked).
fn built() -> &'static (PathBuf, PathBuf) {
    static BUILT: OnceLock<(PathBuf, PathBuf)> = OnceLock::new();
    BUILT.get_or_init(|| {
        let workspace = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
        let target = Path::new(env!("CARGO_TARGET_TMPDIR")).join("ofx-host-target");
        for what in [&["-p", "adam-ofx", "--bin", "gear-comp-ofx-host"][..], &["-p", "adam-ofx-testplugin"][..]] {
            let st = Command::new(env!("CARGO"))
                .args(["build", "--release", "--quiet", "--manifest-path"])
                .arg(workspace.join("Cargo.toml"))
                .args(what)
                .arg("--target-dir")
                .arg(&target)
                .status()
                .expect("cargo runs");
            assert!(st.success(), "{what:?} builds");
        }
        let dir = target.join("release");
        let lib = if cfg!(windows) {
            "adam_ofx_testplugin.dll"
        } else if cfg!(target_os = "macos") {
            "libadam_ofx_testplugin.dylib"
        } else {
            "libadam_ofx_testplugin.so"
        };
        (dir.join(adam_ofx::HOST_EXE), dir.join(lib))
    })
}

/// The test plug-ins described by the host, given to the engine; the host configured.
fn plugins() {
    static DONE: OnceLock<()> = OnceLock::new();
    DONE.get_or_init(|| {
        let (host, lib) = built();
        // one by one: plug-in 1 crashes on purpose while it describes itself
        let mut v: Vec<adam_ofx::PluginDesc> = Vec::new();
        for i in ["0", "2", "3"] {
            let out = Command::new(host).arg("--describe").arg(lib).args(["--index", i]).output().expect("host runs");
            assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
            v.extend(serde_json::from_slice::<Vec<adam_ofx::PluginDesc>>(&out.stdout).expect("descriptions"));
        }
        adam_ofx::registry::set(std::sync::Arc::new(v));
        adam_ofx::client::configure(adam_ofx::client::Config {
            host_exe: host.clone(),
            start_timeout: std::time::Duration::from_secs(60),
            render_timeout: std::time::Duration::from_secs(30),
        });
    });
}

/// A node's rgba at `level`: (width, height, pixels row by row from the top).
fn grab(e: &mut Engine, node: usize, level: u32) -> (usize, usize, Vec<[f32; 4]>) {
    e.graph.rehash(&e.sources);
    let (w, h) = e.graph.size(node, &e.sources);
    let (lw, lh) = level_size(w, h, level);
    let (gx, gy) = tile_grid(lw, lh);
    let ts: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    let t = TILE as usize;
    e.begin_frame();
    let refs = e.eval(node, RGBA, level, &ts);
    e.end_frame();
    let mut img = vec![[0f32; 4]; (lw * lh) as usize];
    for (tc, words) in ts.iter().zip(e.read_tiles_half(&refs)) {
        if words.is_empty() {
            continue;
        }
        let (x0, y0) = (tc.tx as usize * t, tc.ty as usize * t);
        for py in 0..(lh as usize - y0).min(t) {
            for px in 0..(lw as usize - x0).min(t) {
                img[(y0 + py) * lw as usize + x0 + px] = vb_raw(false, &words, None, py * t + px);
            }
        }
    }
    (lw as usize, lh as usize, img)
}

fn half(v: f32) -> f32 {
    half::f16::from_f32(v).to_f32()
}

fn read(e: &mut Engine, w: u32, h: u32) -> usize {
    e.sources.push(Source::synthetic(w, h));
    let s = e.sources.len() - 1;
    e.graph.add("Read", NodeKind::read(s, String::new()), vec![], [0.0, 0.0])
}

fn ofx(id: &str, context: &str, inputs: &[&str], values: &[(&str, OfxValue)]) -> NodeKind {
    NodeKind::Ofx(Box::new(OfxParams {
        plugin: id.into(),
        version: [1, 0],
        label: id.into(),
        context: context.into(),
        inputs: inputs.iter().map(|s| s.to_string()).collect(),
        values: values.iter().map(|(k, v)| (k.to_string(), v.clone())).collect(),
    }))
}

fn set(e: &mut Engine, node: usize, name: &str, v: OfxValue) {
    if let Some(NodeKind::Ofx(op)) = e.graph.get_mut(node).map(|n| &mut n.kind) {
        op.values.insert(name.into(), v);
    }
}

#[test]
fn plugins_render_in_the_graph() {
    let Some(mut e) = engine() else { return };
    plugins();
    let rd = read(&mut e, 300, 200);
    let gain = e.graph.add(
        "GainOffset1",
        ofx(
            "fr.gearproductions.test.GainOffset",
            "Filter",
            &["Source"],
            &[("gain", OfxValue::Number(vec![2.0])), ("offset", OfxValue::Number(vec![0.1, 0.2, 0.3, 0.5]))],
        ),
        vec![Some(rd)],
        [0.0, 100.0],
    );
    for level in [0, 1] {
        let (w, h, src) = grab(&mut e, rd, level);
        let (w2, h2, out) = grab(&mut e, gain, level);
        assert_eq!((w, h), (w2, h2));
        let off = [0.1f32, 0.2, 0.3, 0.5];
        for (i, (s, o)) in src.iter().zip(&out).enumerate() {
            let want: Vec<f32> = (0..4).map(|c| half(s[c] * 2.0 + off[c])).collect();
            assert_eq!(&o[..], &want[..], "level {level}, pixel {i}");
        }
        assert!(e.ofx_error(gain).is_none(), "{:?}", e.ofx_error(gain));
    }
    // two nodes of the same plug-in binary in a row: the upstream one renders first
    let again = e.graph.add(
        "GainOffset2",
        ofx("fr.gearproductions.test.GainOffset", "Filter", &["Source"], &[("gain", OfxValue::Number(vec![0.5]))]),
        vec![Some(gain)],
        [0.0, 150.0],
    );
    // (the upstream node changed: nothing of it cached when the downstream one asks for it)
    set(&mut e, gain, "gain", OfxValue::Number(vec![3.0]));
    let (_, _, out) = grab(&mut e, again, 0);
    let (_, _, first) = grab(&mut e, gain, 0);
    assert!(e.ofx_error(again).is_none(), "{:?}", e.ofx_error(again));
    for (s, o) in first.iter().zip(&out) {
        let want: Vec<f32> = (0..4).map(|c| half(s[c] * 0.5)).collect();
        assert_eq!(&o[..], &want[..]);
    }

    // General context: Other smaller, laid at the bottom left; the mask's alpha
    let small = read(&mut e, 120, 70);
    let blend = e.graph.add(
        "Blend1",
        ofx("fr.gearproductions.test.Blend", "General", &["Source", "Other", "Mask"], &[("mix", OfxValue::Number(vec![1.0]))]),
        vec![Some(rd), Some(small), None],
        [0.0, 200.0],
    );
    assert_eq!(e.graph.get(blend).map(|n| n.kind.input_names()), Some(&["", "other", "mask"][..]));
    let (w, h, _) = grab(&mut e, rd, 0);
    let (_, _, other) = grab(&mut e, small, 0);
    let (_, _, out) = grab(&mut e, blend, 0);
    assert!(e.ofx_error(blend).is_none(), "{:?}", e.ofx_error(blend));
    for y in 0..h {
        for x in 0..w {
            let want = if x < 120 && y >= h - 70 { other[(y - (h - 70)) * 120 + x] } else { [0.0; 4] };
            assert_eq!(out[y * w + x], want, "pixel {x}, {y}");
        }
    }
    // the mask connected: mix × its alpha
    e.graph.get_mut(blend).unwrap().inputs[2] = Some(gain);
    let (_, _, a) = grab(&mut e, rd, 0);
    let (_, _, m) = grab(&mut e, gain, 0);
    let (_, _, out) = grab(&mut e, blend, 0);
    for y in 0..h {
        for x in 0..w {
            let k = m[y * w + x][3];
            let o = if x < 120 && y >= h - 70 { other[(y - (h - 70)) * 120 + x] } else { [0.0; 4] };
            let want: Vec<f32> = (0..4).map(|c| half(a[y * w + x][c] * (1.0 - k) + o[c] * k)).collect();
            assert_eq!(&out[y * w + x][..], &want[..], "pixel {x}, {y}");
        }
    }
}

#[test]
fn missing_or_crashing_plugins_pass_the_input_through() {
    let Some(mut e) = engine() else { return };
    plugins();
    let rd = read(&mut e, 200, 120);
    let (_, _, src) = grab(&mut e, rd, 0);
    // a plug-in this computer does not have
    let gone = e.graph.add("Gone1", ofx("com.example.missing", "Filter", &["Source"], &[]), vec![Some(rd)], [0.0, 100.0]);
    let (_, _, out) = grab(&mut e, gone, 0);
    assert_eq!(out, src);
    assert!(e.ofx_error(gone).is_some_and(|m| m.contains("not found")), "{:?}", e.ofx_error(gone));
    assert!(e.node_issues(gone).iter().any(|i| i.text.contains("not found")));

    // a crash during the render: the input, the reason; then a change renders again
    let n = e.graph.add(
        "GainOffset2",
        ofx(
            "fr.gearproductions.test.GainOffset",
            "Filter",
            &["Source"],
            &[("behaviour", OfxValue::Number(vec![1.0])), ("gain", OfxValue::Number(vec![0.5]))],
        ),
        vec![Some(rd)],
        [0.0, 200.0],
    );
    let (_, _, out) = grab(&mut e, n, 0);
    assert_eq!(out, src);
    assert!(e.ofx_error(n).is_some_and(|m| m.contains("crashed")), "{:?}", e.ofx_error(n));
    set(&mut e, n, "behaviour", OfxValue::Number(vec![0.0]));
    let (_, _, out) = grab(&mut e, n, 0);
    assert!(e.ofx_error(n).is_none(), "{:?}", e.ofx_error(n));
    for (s, o) in src.iter().zip(&out) {
        let want: Vec<f32> = (0..4).map(|c| half(s[c] * 0.5)).collect();
        assert_eq!(&o[..], &want[..]);
    }
}

/// What an OFX node costs per 4K frame (run by hand: `--ignored --nocapture`): the plug-in's
/// frame rendered again on each run (its gain changes), against a native node doing the same
/// per-pixel work on the card (a Grade) and the Read alone. Medians of 10 runs.
#[test]
#[ignore]
fn ofx_frame_cost_4k() {
    let Some(mut e) = engine() else { return };
    plugins();
    let rd = read(&mut e, 3840, 2160);
    let n = e.graph.add("GainOffset1", ofx("fr.gearproductions.test.GainOffset", "Filter", &["Source"], &[]), vec![Some(rd)], [0.0, 100.0]);
    let grade = e.graph.add("Grade1", NodeKind::Grade, vec![Some(rd), None], [0.0, 100.0]);
    let (gx, gy) = tile_grid(3840, 2160);
    let ts: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    let time = |e: &mut Engine, node: usize, k: usize| -> f64 {
        if node == n {
            set(e, n, "gain", OfxValue::Number(vec![1.0 + k as f64 * 0.01]));
        } else if let Some(nd) = e.graph.get_mut(node) {
            // a new value: computed again
            if node == grade {
                nd.params[3] = 1.0 + k as f32 * 0.01;
            }
        }
        let t = std::time::Instant::now();
        e.begin_frame();
        let _ = e.eval(node, RGBA, 0, &ts);
        e.end_frame();
        let _ = e.finish_work();
        t.elapsed().as_secs_f64() * 1e3
    };
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    // warm up: the Read loaded, the host started
    for k in 0..3 {
        time(&mut e, n, k);
        time(&mut e, grade, k);
    }
    let ofx: Vec<f64> = (10..20).map(|k| time(&mut e, n, k)).collect();
    let native: Vec<f64> = (10..20).map(|k| time(&mut e, grade, k)).collect();
    println!("4K frame: OFX node {:.1} ms, Grade on the card {:.1} ms (medians of 10)", median(ofx), median(native));
}

/// In the background, the node seen at two sizes at once (the viewer's, and the smaller one of
/// the histogram or of a thumbnail): each is rendered once, then nothing renders any more. One
/// frame was kept per node: each size replaced the other's, and both rendered again for ever.
#[test]
fn two_sizes_seen_at_once_render_once_each() {
    let Some(mut e) = engine() else { return };
    plugins();
    e.ofx_async = true;
    let rd = read(&mut e, 640, 360);
    let n = e.graph.add("Gain1", ofx("fr.gearproductions.test.GainOffset", "Filter", &["Source"], &[("gain", OfxValue::Number(vec![2.0]))]), vec![Some(rd)], [0.0, 100.0]);
    for gain in [2.0, 3.0] {
        if let Some(NodeKind::Ofx(op)) = e.graph.get_mut(n).map(|nd| &mut nd.kind) {
            op.values.insert("gain".into(), OfxValue::Number(vec![gain]));
        }
        let t0 = std::time::Instant::now();
        let mut quiet = 0;
        while quiet < 20 {
            assert!(t0.elapsed().as_secs() < 30, "still rendering");
            let (_, _, big) = grab(&mut e, n, 1);
            let (_, _, small) = grab(&mut e, n, 2);
            quiet = if e.ofx_busy() { 0 } else { quiet + 1 };
            if quiet == 20 {
                for (level, got) in [(1, big), (2, small)] {
                    let (_, _, src) = grab(&mut e, rd, level);
                    assert!(got.iter().zip(&src).all(|(g, s)| (g[0] - s[0] * gain as f32).abs() <= 2e-3 * (1.0 + g[0].abs())), "level {level}");
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }
}

/// In the background (as in the window): a plug-in taking two seconds never holds the viewer's
/// frames. They keep their usual time, showing the input until the frame comes back, then the
/// frame; settings changed during the render make one more render (the newest settings), not
/// a queue. The frame times are printed (`--nocapture`). Not on Microsoft's software renderer
/// (a Windows machine with no card and no Vulkan): a viewer frame takes two seconds there.
#[test]
fn background_render_keeps_the_viewer_fast() {
    let Ok((mut e, device, _)) = adam_render::headless_engine(256) else { return };
    if adam_engine::soft_gpu::is_warp(&device.adapter_info()) {
        return;
    }
    plugins();
    e.ofx_async = true;
    let rd = read(&mut e, 1920, 1080);
    let n = e.graph.add(
        "Slow1",
        ofx(
            "fr.gearproductions.test.GainOffset",
            "Filter",
            &["Source"],
            &[("behaviour", OfxValue::Number(vec![5.0])), ("gain", OfxValue::Number(vec![2.0]))],
        ),
        vec![Some(rd)],
        [0.0, 100.0],
    );
    let (_, _, src) = grab(&mut e, rd, 0);
    let want = |g: f32| -> Vec<[f32; 4]> { src.iter().map(|s| [half(s[0] * g), half(s[1] * g), half(s[2] * g), half(s[3] * g)]).collect() };
    let t0 = std::time::Instant::now();
    let mut times = Vec::new();
    let mut first = None;
    let mut changed = false;
    // a viewer frame: the node's tiles evaluated (the card's work waited for), not read back
    let (gx, gy) = tile_grid(1920, 1080);
    let ts: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
    let frame = |e: &mut Engine| -> f64 {
        let t = std::time::Instant::now();
        e.begin_frame();
        let _ = e.eval(n, RGBA, 0, &ts);
        e.end_frame();
        let _ = e.finish_work();
        t.elapsed().as_secs_f64() * 1e3
    };
    let out = loop {
        times.push(frame(&mut e));
        let (_, _, out) = grab(&mut e, n, 0);
        if first.is_none() {
            first = Some(out.clone());
            assert!(e.ofx_busy());
            assert!(e.node_issues(n).iter().any(|i| i.text.contains("rendering")), "{:?}", e.node_issues(n));
        }
        // half a second in, the gain changes three times: the render under way finishes, then
        // only the newest settings render
        if !changed && t0.elapsed().as_secs_f64() > 0.5 {
            for g in [3.0, 4.0, 5.0] {
                if let Some(NodeKind::Ofx(op)) = e.graph.get_mut(n).map(|nd| &mut nd.kind) {
                    op.values.insert("gain".into(), OfxValue::Number(vec![g]));
                }
                let _ = grab(&mut e, n, 0);
            }
            changed = true;
        }
        if changed && !e.ofx_busy() && e.ofx_error(n).is_none() && out == want(5.0) {
            break out;
        }
        assert!(t0.elapsed().as_secs() < 30, "the frame never came");
        std::thread::sleep(std::time::Duration::from_millis(5));
    };
    let total = t0.elapsed().as_secs_f64();
    assert_eq!(first.as_deref(), Some(&src[..]), "the input shown while the plug-in renders");
    assert_eq!(out, want(5.0));
    let mut sorted = times.clone();
    sorted.sort_by(f64::total_cmp);
    let (median, worst) = (sorted[sorted.len() / 2], sorted[sorted.len() - 1]);
    // the same frames once nothing renders, for comparison
    let mut idle: Vec<f64> = (0..20).map(|_| frame(&mut e)).collect();
    idle.sort_by(f64::total_cmp);
    println!(
        "background render, 1920 x 1080: {} viewer frames in {total:.2} s while the plug-in rendered: median {median:.1} ms, slowest {worst:.1} ms; idle frames median {:.1} ms",
        times.len(),
        idle[idle.len() / 2]
    );
    // two renders of two seconds each (the first, then the newest settings): the viewer's frames
    // stayed short all along (the slowest one reads the input back for a render)
    assert!(total > 3.5, "two renders, not one: {total:.2} s");
    assert!(total < 8.0, "no queue of renders: {total:.2} s");
    assert!(worst < 500.0, "a viewer frame waited for the plug-in: {worst:.1} ms");
}
