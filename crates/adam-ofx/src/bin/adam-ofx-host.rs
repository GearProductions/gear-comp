//! gear-comp-ofx-host: the process OpenFX plug-ins are loaded in, never the application itself (a
//! plug-in that crashes takes this process down, not Gear Comp).
//!
//!   gear-comp-ofx-host --describe <binary.ofx> [--index N]
//!       loads the binary and describes its plug-ins (or plug-in N only): the JSON list of their
//!       descriptions on stdout, exit 0. A plug-in that fails while the others work is a line
//!       `plugin-failed<TAB>index<TAB>id<TAB>reason` on stderr. The binary unusable, or none of
//!       its plug-ins described: the reason on stderr, exit 1.
//!   gear-comp-ofx-host --count <binary.ofx>
//!       the number of plug-ins of the binary (no plug-in code run besides that count).
//!   gear-comp-ofx-host --serve <binary.ofx>
//!       renders the binary's plug-ins for the application until its standard input closes
//!       (adam_ofx::proto says how).
//!   gear-comp-ofx-host --bench-echo <file> <floats>
//!       transport measurement (examples/transport_bench.rs): maps the file, and for each
//!       `go` line on stdin applies a per-pixel operation in place on all cores, then answers
//!       `done`.

use adam_ofx::ffi::OfxGetNumberOfPluginsFn;
use adam_ofx::host::{describe_binary, Outcome};
use std::io::{BufRead, Write};
use std::path::Path;

fn usage() -> ! {
    eprintln!(
        "usage: gear-comp-ofx-host --describe <binary.ofx> [--index N] | --count <binary.ofx> | --serve <binary.ofx> | --bench-echo <file> <floats>"
    );
    std::process::exit(2)
}

/// No system dialog when a plug-in crashes: the process just ends, and the scan reads its exit.
#[cfg(windows)]
fn quiet_crashes() {
    #[link(name = "kernel32")]
    extern "system" {
        fn SetErrorMode(mode: u32) -> u32;
    }
    // SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX
    unsafe { SetErrorMode(0x0001 | 0x0002 | 0x8000) };
}
#[cfg(not(windows))]
fn quiet_crashes() {}

fn main() {
    quiet_crashes();
    let args: Vec<String> = std::env::args().collect();
    let code = match args.get(1).map(String::as_str) {
        Some("--describe") => {
            let bin = args.get(2).unwrap_or_else(|| usage());
            let only = match (args.get(3).map(String::as_str), args.get(4)) {
                (Some("--index"), Some(n)) => Some(n.parse::<usize>().unwrap_or_else(|_| usage())),
                (None, _) => None,
                _ => usage(),
            };
            describe(Path::new(bin), only)
        }
        Some("--count") => count(Path::new(args.get(2).unwrap_or_else(|| usage()))),
        Some("--serve") => adam_ofx::server::serve(Path::new(args.get(2).unwrap_or_else(|| usage()))),
        Some("--bench-echo") => {
            let file = args.get(2).unwrap_or_else(|| usage());
            let n: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or_else(|| usage());
            bench_echo(Path::new(file), n)
        }
        _ => usage(),
    };
    std::process::exit(code)
}

fn describe(bin: &Path, only: Option<usize>) -> i32 {
    // SAFETY: this process exists to run plug-in code
    let outcomes = match unsafe { describe_binary(bin, only) } {
        Ok(o) => o,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let mut described = Vec::new();
    let mut failures = Vec::new();
    for o in outcomes {
        match o {
            Outcome::Described(d) => described.push(*d),
            Outcome::Failed { index, id, reason } => failures.push((index, id, reason)),
        }
    }
    if described.is_empty() {
        match failures.as_slice() {
            [] if only.is_some() => eprintln!("no plug-in {} in the binary", only.unwrap_or(0)),
            [] => eprintln!("the binary has no plug-in"),
            [(_, id, reason)] => eprintln!("{}{reason}", if id.is_empty() { String::new() } else { format!("{id}: ") }),
            many => eprintln!("{}", many.iter().map(|(i, id, r)| format!("#{i} {id}: {r}")).collect::<Vec<_>>().join("; ")),
        }
        return 1;
    }
    for (i, id, reason) in &failures {
        eprintln!("plugin-failed\t{i}\t{}\t{}", id.replace(['\t', '\n'], " "), reason.replace(['\t', '\n'], " "));
    }
    match serde_json::to_string(&described) {
        Ok(s) => {
            let mut out = std::io::stdout().lock();
            let _ = out.write_all(s.as_bytes());
            let _ = out.flush();
            0
        }
        Err(e) => {
            eprintln!("cannot write the descriptions: {e}");
            1
        }
    }
}

fn count(bin: &Path) -> i32 {
    // this process exists to run plug-in code (here only the binary's initialisation and its
    // count)
    let lib = match adam_ofx::host::load_library(bin) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let n = unsafe {
        match lib.get::<OfxGetNumberOfPluginsFn>(adam_ofx::ffi::SYM_GET_NUMBER_OF_PLUGINS) {
            Ok(f) => f(),
            Err(_) => {
                eprintln!("not an OFX plug-in binary (no OfxGetNumberOfPlugins)");
                return 1;
            }
        }
    };
    println!("{n}");
    std::mem::forget(lib);
    0
}

/// The operation of the transport measurement, the same in both processes: a gain and an
/// offset on every value, on all cores.
pub fn bench_op(px: &mut [f32]) {
    use rayon::prelude::*;
    px.par_chunks_mut(1 << 16).for_each(|c| {
        for v in c {
            *v = *v * 0.5 + 0.25;
        }
    });
}

fn bench_echo(file: &Path, n: usize) -> i32 {
    let f = match std::fs::OpenOptions::new().read(true).write(true).open(file) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("{}: {e}", file.display());
            return 1;
        }
    };
    // SAFETY: the file is the measurement's own; the parent does not touch it between `go` and
    // `done`
    let mut map = match unsafe { memmap2::MmapMut::map_mut(&f) } {
        Ok(m) => m,
        Err(e) => {
            eprintln!("map: {e}");
            return 1;
        }
    };
    if map.len() < n * 4 {
        eprintln!("file smaller than {n} floats");
        return 1;
    }
    let stdin = std::io::stdin();
    let mut out = std::io::stdout().lock();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        match line.trim() {
            "go" => {
                let px: &mut [f32] = bytemuck_cast(&mut map[..n * 4]);
                bench_op(px);
                if writeln!(out, "done").and_then(|_| out.flush()).is_err() {
                    break;
                }
            }
            "quit" => break,
            _ => {}
        }
    }
    0
}

/// The mapped bytes as floats (the mapping is page-aligned).
fn bytemuck_cast(b: &mut [u8]) -> &mut [f32] {
    assert!(b.as_ptr() as usize % 4 == 0 && b.len() % 4 == 0);
    // SAFETY: aligned, whole floats, any bit pattern is a float
    unsafe { std::slice::from_raw_parts_mut(b.as_mut_ptr() as *mut f32, b.len() / 4) }
}
