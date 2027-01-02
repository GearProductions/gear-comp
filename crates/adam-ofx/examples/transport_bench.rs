//! What a separate plug-in process costs per frame: a 3840 × 2160 RGBA float frame (≈133 MB)
//! written into a memory-mapped file shared with a `gear-comp-ofx-host --bench-echo` process, which
//! reads it in place, applies a trivial per-pixel operation on all cores and answers; the
//! result read back. Compared with the same operation in this process. Medians over 20 runs
//! (after 3 warm-up runs). No GPU involved.
//!
//!   cargo build --release -p adam-ofx --bins --examples
//!   <target>/release/examples/transport_bench      (GEAR_COMP_OFX_HOST=<path> to name the host)

use rayon::prelude::*;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::Instant;

const W: usize = 3840;
const H: usize = 2160;
const RUNS: usize = 20;
const WARMUP: usize = 3;

/// The operation, the same as the host's (`bench_op` of gear-comp-ofx-host).
fn op(px: &mut [f32]) {
    px.par_chunks_mut(1 << 16).for_each(|c| {
        for v in c {
            *v = *v * 0.5 + 0.25;
        }
    });
}

/// A parallel copy (all cores, as the application would copy a frame).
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

fn host_exe() -> PathBuf {
    if let Some(p) = std::env::var_os("GEAR_COMP_OFX_HOST") {
        return PathBuf::from(p);
    }
    // <target>/<profile>/examples/transport_bench → <target>/<profile>/gear-comp-ofx-host
    let exe = std::env::current_exe().expect("own path");
    exe.parent().and_then(|p| p.parent()).map(|p| p.join(adam_ofx::HOST_EXE)).expect("host path")
}

fn main() {
    let n = W * H * 4;
    let bytes = n * 4;
    let host = host_exe();
    assert!(host.is_file(), "{} not built: cargo build --release -p adam-ofx --bins", host.display());
    println!("frame {W} x {H} RGBA f32: {:.1} MB, {} threads, {RUNS} runs", bytes as f64 / 1e6, rayon::current_num_threads());

    let frame: Vec<f32> = (0..n).map(|i| (i % 4099) as f32 / 4099.0).collect();
    let mut back = vec![0f32; n];

    // the shared frame: a mapped temporary file
    let file = std::env::temp_dir().join(format!("adam-ofx-bench-{}.bin", std::process::id()));
    let mut oo = std::fs::OpenOptions::new();
    oo.read(true).write(true).create(true).truncate(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // FILE_ATTRIBUTE_TEMPORARY: kept in memory rather than written to the disk
        oo.attributes(0x100);
    }
    let f = oo.open(&file).expect("temporary file");
    f.set_len(bytes as u64).expect("size");
    // SAFETY: the file is this measurement's own; the child touches it only between go and done
    let mut map = unsafe { memmap2::MmapMut::map_mut(&f).expect("map") };
    let shared: &mut [f32] = unsafe { std::slice::from_raw_parts_mut(map.as_mut_ptr() as *mut f32, n) };

    let mut child = Command::new(&host)
        .arg("--bench-echo")
        .arg(&file)
        .arg(n.to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("host starts");
    let mut to = child.stdin.take().expect("stdin");
    let mut from = BufReader::new(child.stdout.take().expect("stdout"));
    let mut line = String::new();

    let (mut t_in, mut t_round, mut t_out, mut t_total) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for run in 0..WARMUP + RUNS {
        let t0 = Instant::now();
        copy(shared, &frame);
        let t1 = Instant::now();
        to.write_all(b"go\n").and_then(|_| to.flush()).expect("send");
        line.clear();
        from.read_line(&mut line).expect("answer");
        assert_eq!(line.trim(), "done", "host answered {line:?}");
        let t2 = Instant::now();
        copy(&mut back, shared);
        let t3 = Instant::now();
        if run >= WARMUP {
            t_in.push((t1 - t0).as_secs_f64() * 1e3);
            t_round.push((t2 - t1).as_secs_f64() * 1e3);
            t_out.push((t3 - t2).as_secs_f64() * 1e3);
            t_total.push((t3 - t0).as_secs_f64() * 1e3);
        }
    }
    let _ = to.write_all(b"quit\n");
    drop(to);
    let _ = child.wait();
    assert!((back[5] - (frame[5] * 0.5 + 0.25)).abs() < 1e-6, "the host's result came back");

    // the same operation in this process, on a copy of the frame
    let mut work = frame.clone();
    let mut t_local = Vec::new();
    let mut t_local_copy = Vec::new();
    for run in 0..WARMUP + RUNS {
        let t0 = Instant::now();
        op(&mut work);
        let t1 = Instant::now();
        copy(&mut work, &frame);
        op(&mut work);
        let t2 = Instant::now();
        if run >= WARMUP {
            t_local.push((t1 - t0).as_secs_f64() * 1e3);
            t_local_copy.push((t2 - t1).as_secs_f64() * 1e3);
        }
    }

    drop(map);
    drop(f);
    let _ = std::fs::remove_file(&file);

    let (m_in, m_round, m_out, m_total) = (median(&mut t_in), median(&mut t_round), median(&mut t_out), median(&mut t_total));
    let (m_local, m_local_copy) = (median(&mut t_local), median(&mut t_local_copy));
    println!();
    println!("separate process (median ms per frame)");
    println!("  copy into the shared mapping       {m_in:8.2}");
    println!("  signal + operation + answer        {m_round:8.2}");
    println!("  copy back from the mapping         {m_out:8.2}");
    println!("  total                              {m_total:8.2}");
    println!("in this process (median ms per frame)");
    println!("  operation in place                 {m_local:8.2}");
    println!("  copy + operation                   {m_local_copy:8.2}");
    println!();
    println!(
        "overhead of the separate process: {:.2} ms per frame ({:.2} ms more than copy + operation here)",
        m_total - m_local,
        m_total - m_local_copy
    );
}
