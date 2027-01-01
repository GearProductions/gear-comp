//! Rendering through the real `gear-comp-ofx-host --serve`, with the test plug-ins that render
//! (crate adam-ofx-testplugin): pixels checked exactly, parameter values of every supported
//! type through the variadic suite functions, animation, the General context's extra and
//! alpha inputs, a crash and a hang during a render (the next render works again).

mod common;

use adam_ofx::client::{self, Config, Job};
use adam_ofx::proto::{AnimIn, ParamIn, ParamValue};
use common::plugin_dir;
use std::path::Path;
use std::sync::Once;
use std::time::{Duration, Instant};

const GAIN_OFFSET: usize = 2;
const BLEND: usize = 3;

fn setup() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        client::configure(Config {
            host_exe: env!("CARGO_BIN_EXE_gear-comp-ofx-host").into(),
            start_timeout: Duration::from_secs(60),
            render_timeout: Duration::from_secs(4),
        })
    });
}

fn num(name: &str, v: &[f64]) -> ParamIn {
    ParamIn { name: name.into(), value: ParamValue::Number(v.to_vec()), anim: None }
}

fn job<'a>(bin: &'a Path, index: usize, context: &'a str, connected: Vec<bool>, params: Vec<ParamIn>) -> Job<'a> {
    Job {
        binary: bin,
        index,
        context,
        instance: 7,
        time: 1.0,
        scale: 1.0,
        full: (37, 23),
        size: (37, 23),
        connected,
        params,
        fps: 24.0,
        range: (1.0, 10.0),
    }
}

/// A test image: different values everywhere, alpha included.
fn pattern(n: usize, seed: f32) -> Vec<f32> {
    (0..n * 4).map(|i| ((i as f32 * 0.137 + seed).sin() * 0.5 + 0.5) * if i % 4 == 3 { 1.0 } else { 2.0 }).collect()
}

/// Renders `job` with `inputs` (one per connected input, in order): the output, or the error.
fn run(job: &Job, inputs: &[Vec<f32>]) -> Result<(Vec<f32>, client::Done), String> {
    let mut out = Vec::new();
    let mut k = 0;
    let order: Vec<usize> = job.connected.iter().enumerate().filter(|(_, c)| **c).map(|(i, _)| i).collect();
    let done = client::render(
        job,
        |i, px| {
            assert_eq!(i, order[k]);
            px.copy_from_slice(&inputs[k]);
            k += 1;
        },
        |px| out = px.to_vec(),
    )?;
    Ok((out, done))
}

fn gain_offset(src: &[f32], gain: f32, off: [f32; 4]) -> Vec<f32> {
    src.iter().enumerate().map(|(i, v)| v * gain + off[i % 4]).collect()
}

#[test]
fn renders_pixels_and_parameters() {
    setup();
    let (root, bin) = plugin_dir("render-gain");
    let n = 37 * 23;
    let src = pattern(n, 0.3);

    // gain and offset, pixel for pixel
    let params = vec![num("gain", &[2.0]), num("offset", &[0.1, 0.2, 0.3, 0.5])];
    let j = job(&bin, GAIN_OFFSET, "Filter", vec![true], params.clone());
    let (out, done) = run(&j, std::slice::from_ref(&src)).expect("renders");
    assert!(done.started);
    assert_eq!(out, gain_offset(&src, 2.0, [0.1, 0.2, 0.3, 0.5]));

    // every type of parameter read back by the plug-in (its message, printf-formatted)
    let report = vec![
        num("gain", &[2.0]),
        num("offset", &[0.1, 0.2, 0.3, 0.5]),
        ParamIn { name: "on".into(), value: ParamValue::Bool(true), anim: None },
        num("count", &[7.0]),
        num("pos", &[1.5, -2.0]),
        num("ipos", &[3.0, 9.0]),
        num("rgb", &[0.25, 0.5, 0.75]),
        ParamIn { name: "label".into(), value: ParamValue::Text("hello".into()), anim: None },
        num("behaviour", &[4.0]),
    ];
    let j = job(&bin, GAIN_OFFSET, "Filter", vec![true], report.clone());
    let (out, done) = run(&j, std::slice::from_ref(&src)).expect("renders");
    assert!(!done.started, "the same host process");
    assert_eq!(out, gain_offset(&src, 2.0, [0.1, 0.2, 0.3, 0.5]));
    let m = done.messages.join("\n");
    assert!(m.contains("gain=2 offset=0.1,0.2,0.3,0.5 on=1 count=7 pos=1.5,-2 ipos=3,9 rgb=0.25,0.5,0.75 label=hello keys=0 deriv=0"), "{m}");

    // animation: the value at the render's time from the samples, the keys, the derivative
    let mut anim = report.clone();
    anim[0] = ParamIn {
        name: "gain".into(),
        value: ParamValue::Number(vec![1.0]),
        anim: Some(AnimIn { first: 0.0, samples: (0..6).map(|i| vec![1.0 + i as f64]).collect(), keys: vec![0.0, 5.0] }),
    };
    let mut j = job(&bin, GAIN_OFFSET, "Filter", vec![true], anim);
    j.time = 2.0;
    let (out, done) = run(&j, std::slice::from_ref(&src)).expect("renders");
    assert_eq!(out, gain_offset(&src, 3.0, [0.1, 0.2, 0.3, 0.5]));
    assert!(done.messages.join("\n").contains("gain=3 ") && done.messages.join("\n").contains("keys=2 deriv=1"), "{:?}", done.messages);

    // a boolean off: the image passes
    let mut off = params.clone();
    off.push(ParamIn { name: "on".into(), value: ParamValue::Bool(false), anim: None });
    let (out, _) = run(&job(&bin, GAIN_OFFSET, "Filter", vec![true], off), std::slice::from_ref(&src)).expect("renders");
    assert_eq!(out, src);

    // InstanceChanged: a gain above 100 makes the plug-in write its label, which stays while the
    // application sends the same label
    let mut big = report.clone();
    big[0] = num("gain", &[150.0]);
    let (_, done) = run(&job(&bin, GAIN_OFFSET, "Filter", vec![true], big), std::slice::from_ref(&src)).expect("renders");
    assert!(done.messages.join("\n").contains("label=big"), "{:?}", done.messages);

    // a reduced level: the same images at half the size
    let mut j = job(&bin, GAIN_OFFSET, "Filter", vec![true], params);
    j.scale = 0.5;
    j.size = (19, 12);
    let small = pattern(19 * 12, 0.9);
    let (out, _) = run(&j, std::slice::from_ref(&small)).expect("renders");
    assert_eq!(out, gain_offset(&small, 2.0, [0.1, 0.2, 0.3, 0.5]));

    client::stop(&bin);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn general_context_extra_and_alpha_inputs() {
    setup();
    let (root, bin) = plugin_dir("render-blend");
    let n = 37 * 23;
    let (a, b, m) = (pattern(n, 0.1), pattern(n, 1.7), pattern(n, 2.9));
    let blend = |a: &[f32], b: Option<&[f32]>, m: Option<&[f32]>, mix: f32| -> Vec<f32> {
        (0..n * 4)
            .map(|i| {
                let k = mix * m.map(|m| m[(i / 4) * 4 + 3]).unwrap_or(1.0);
                a[i] * (1.0 - k) + b.map(|b| b[i]).unwrap_or(0.0) * k
            })
            .collect()
    };
    let p = vec![num("mix", &[0.25])];
    let (out, _) = run(&job(&bin, BLEND, "General", vec![true, true, true], p.clone()), &[a.clone(), b.clone(), m.clone()]).expect("renders");
    assert_eq!(out, blend(&a, Some(&b), Some(&m), 0.25));
    // the optional inputs disconnected
    let (out, _) = run(&job(&bin, BLEND, "General", vec![true, false, false], p.clone()), std::slice::from_ref(&a)).expect("renders");
    assert_eq!(out, blend(&a, None, None, 0.25));
    // the mask alone
    let (out, _) = run(&job(&bin, BLEND, "General", vec![true, false, true], p), &[a.clone(), m.clone()]).expect("renders");
    assert_eq!(out, blend(&a, None, Some(&m), 0.25));
    assert_eq!(client::instance_inputs(&bin, 7), Some(vec!["Source".to_string(), "Other".into(), "Mask".into()]));
    // a taller frame: rendered in bands of rows at the same time (the plug-in is fully thread
    // safe and asks the host to thread it), the same pixels
    let (w, h) = (64usize, 400usize);
    let (a, b, m) = (pattern(w * h, 0.4), pattern(w * h, 1.1), pattern(w * h, 2.2));
    let mut j = job(&bin, BLEND, "General", vec![true, true, true], vec![num("mix", &[0.75])]);
    j.full = (w as u32, h as u32);
    j.size = j.full;
    let (out, _) = run(&j, &[a.clone(), b.clone(), m.clone()]).expect("renders");
    let want: Vec<f32> = (0..w * h * 4)
        .map(|i| {
            let k = 0.75 * m[(i / 4) * 4 + 3];
            a[i] * (1.0 - k) + b[i] * k
        })
        .collect();
    assert_eq!(out, want);
    client::stop(&bin);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn crash_during_render_is_recovered() {
    setup();
    let (root, bin) = plugin_dir("render-crash");
    let src = pattern(37 * 23, 0.5);
    let e = run(&job(&bin, GAIN_OFFSET, "Filter", vec![true], vec![num("behaviour", &[1.0])]), std::slice::from_ref(&src)).expect_err("crashes");
    assert!(e.contains("crashed"), "{e}");
    assert!(!client::is_running(&bin));
    // the next render starts a new process and makes the instance again
    let (out, done) =
        run(&job(&bin, GAIN_OFFSET, "Filter", vec![true], vec![num("behaviour", &[0.0]), num("gain", &[0.5])]), std::slice::from_ref(&src))
            .expect("renders again");
    assert!(done.started);
    assert_eq!(out, gain_offset(&src, 0.5, [0.0; 4]));
    client::stop(&bin);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn hang_times_out_and_failure_is_reported() {
    setup();
    let (root, bin) = plugin_dir("render-hang");
    let src = pattern(37 * 23, 0.5);
    // a refusal: the plug-in's persistent message, the process kept
    let e = run(&job(&bin, GAIN_OFFSET, "Filter", vec![true], vec![num("behaviour", &[3.0])]), std::slice::from_ref(&src)).expect_err("fails");
    assert!(e.contains("refused: code 42"), "{e}");
    assert!(client::is_running(&bin));
    // a hang: stopped after the frame's limit (4 s here)
    let t0 = Instant::now();
    let e = run(&job(&bin, GAIN_OFFSET, "Filter", vec![true], vec![num("behaviour", &[2.0])]), std::slice::from_ref(&src)).expect_err("times out");
    assert!(e.contains("did not answer"), "{e}");
    assert!(t0.elapsed() < Duration::from_secs(20), "{:?}", t0.elapsed());
    assert!(!client::is_running(&bin));
    let (out, done) =
        run(&job(&bin, GAIN_OFFSET, "Filter", vec![true], vec![num("behaviour", &[0.0])]), std::slice::from_ref(&src)).expect("renders again");
    assert!(done.started);
    assert_eq!(out, src);
    client::stop(&bin);
    let _ = std::fs::remove_dir_all(&root);
}
