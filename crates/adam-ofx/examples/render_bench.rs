//! What rendering a frame through a plug-in host process costs: a 3840 × 2160 RGBA float frame
//! rendered by the test plug-in `GainOffset` (crate adam-ofx-testplugin) through
//! `adam_ofx::client::render`: the input written into the shared file, the plug-in run in
//! `gear-comp-ofx-host --serve`, the output read back. Compared with the same work in this process
//! (copy in, the same per-pixel operation on all cores, copy out) and with a plain copy (what a
//! node that passes its input through would cost on the processor). Medians over 20 frames
//! after 3 warm-up frames. No GPU involved.
//!
//!   cargo build --release -p adam-ofx --bins --examples
//!   cargo build --release -p adam-ofx-testplugin
//!   <target>/release/examples/render_bench <target>/release/adam_ofx_testplugin.dll
//!   (GEAR_COMP_OFX_HOST=<path> to name the host)

use adam_ofx::client::{self, Config, Job};
use adam_ofx::proto::{ParamIn, ParamValue};
use rayon::prelude::*;
use std::path::PathBuf;
use std::time::{Duration, Instant};

const W: u32 = 3840;
const H: u32 = 2160;
const RUNS: usize = 20;
const WARMUP: usize = 3;

fn copy(dst: &mut [f32], src: &[f32]) {
    dst.par_chunks_mut(1 << 16).zip(src.par_chunks(1 << 16)).for_each(|(d, s)| d.copy_from_slice(s));
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) * 0.5
    }
}

fn main() {
    let plugin = PathBuf::from(std::env::args().nth(1).expect("usage: render_bench <adam_ofx_testplugin binary>"));
    let host = std::env::var_os("GEAR_COMP_OFX_HOST").map(PathBuf::from).unwrap_or_else(|| {
        let exe = std::env::current_exe().expect("own path");
        exe.parent().and_then(|p| p.parent()).map(|p| p.join(adam_ofx::HOST_EXE)).expect("host path")
    });
    assert!(host.is_file(), "{} not built", host.display());
    client::configure(Config { host_exe: host, start_timeout: Duration::from_secs(60), render_timeout: Duration::from_secs(60) });
    let n = (W * H * 4) as usize;
    println!("frame {W} x {H} RGBA f32: {:.1} MB, {} threads, {RUNS} frames", (n * 4) as f64 / 1e6, rayon::current_num_threads());
    let src: Vec<f32> = (0..n).map(|i| (i % 1000) as f32 * 0.001).collect();
    let mut dst = vec![0f32; n];

    // a plain copy: a node passing its input through, on the processor
    let mut t_copy = Vec::new();
    for k in 0..RUNS + WARMUP {
        let t = Instant::now();
        copy(&mut dst, &src);
        if k >= WARMUP {
            t_copy.push(t.elapsed().as_secs_f64() * 1e3);
        }
    }

    // the same work in this process: copy in, gain and offset, copy out
    let mut buf = vec![0f32; n];
    let mut t_local = Vec::new();
    for k in 0..RUNS + WARMUP {
        let t = Instant::now();
        copy(&mut buf, &src);
        buf.par_chunks_mut(1 << 16).for_each(|c| {
            for (i, v) in c.iter_mut().enumerate() {
                *v = *v * 1.5 + [0.1f32, 0.2, 0.3, 0.0][i % 4];
            }
        });
        copy(&mut dst, &buf);
        if k >= WARMUP {
            t_local.push(t.elapsed().as_secs_f64() * 1e3);
        }
    }

    // through the host process
    let params = vec![
        ParamIn { name: "gain".into(), value: ParamValue::Number(vec![1.5]), anim: None },
        ParamIn { name: "offset".into(), value: ParamValue::Number(vec![0.1, 0.2, 0.3, 0.0]), anim: None },
    ];
    let job = Job {
        binary: &plugin,
        index: 2,
        context: "Filter",
        instance: 1,
        time: 1.0,
        scale: 1.0,
        full: (W, H),
        size: (W, H),
        connected: vec![true],
        params,
        fps: 24.0,
        range: (1.0, 100.0),
    };
    let (mut t_all, mut t_rt, mut t_plugin, mut t_fill, mut t_read) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for k in 0..RUNS + WARMUP {
        let t = Instant::now();
        let mut fill_ms = 0.0;
        let mut read_ms = 0.0;
        let done = client::render(
            &job,
            |_, px| {
                let t = Instant::now();
                copy(px, &src);
                fill_ms = t.elapsed().as_secs_f64() * 1e3;
            },
            |px| {
                let t = Instant::now();
                copy(&mut dst, px);
                read_ms = t.elapsed().as_secs_f64() * 1e3;
            },
        )
        .expect("renders");
        if k >= WARMUP {
            t_all.push(t.elapsed().as_secs_f64() * 1e3);
            t_rt.push(done.round_trip.as_secs_f64() * 1e3);
            t_plugin.push(done.plugin.as_secs_f64() * 1e3);
            t_fill.push(fill_ms);
            t_read.push(read_ms);
        }
    }
    assert!((dst[5] - (src[5] * 1.5 + 0.2)).abs() < 1e-6, "the plug-in's result");
    client::shutdown();
    println!("plain copy (passthrough on the processor):  {:6.1} ms", median(&mut t_copy));
    println!("in process (copy in, operation, copy out):  {:6.1} ms", median(&mut t_local));
    println!("host process, whole frame:                  {:6.1} ms", median(&mut t_all));
    println!("  input written into the shared file:       {:6.1} ms", median(&mut t_fill));
    println!("  request to reply (plug-in included):      {:6.1} ms", median(&mut t_rt));
    println!("    of which the plug-in's actions:         {:6.1} ms", median(&mut t_plugin));
    println!("  output read from the shared file:         {:6.1} ms", median(&mut t_read));
}
