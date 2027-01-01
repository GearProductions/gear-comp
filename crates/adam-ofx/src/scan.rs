//! The scan of the plug-in folders: bundles found in `OFX_PLUGIN_PATH` and the system's standard
//! folder, each binary described by `gear-comp-ofx-host --describe` in a process of its own (killed
//! after a timeout), the results kept in a cache file keyed by the binary's path, size and
//! modification time. A binary that failed is cached as failed with its reason and not tried
//! again until it changes; one that only ran out of time is tried again at the next scan.

use crate::desc::PluginDesc;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, UNIX_EPOCH};

/// How long one binary may take to describe itself before its host process is killed.
pub const DESCRIBE_TIMEOUT: Duration = Duration::from_secs(10);

/// The cache file's format: a cache of another format is ignored (everything described again).
const CACHE_FORMAT: u32 = 1;

/// The name of the host program.
pub const HOST_EXE: &str = if cfg!(windows) { "gear-comp-ofx-host.exe" } else { "gear-comp-ofx-host" };

/// The folder of a bundle's binaries for this system.
pub const ARCH_DIR: &str = if cfg!(target_os = "windows") {
    "Win64"
} else if cfg!(target_os = "macos") {
    "MacOS"
} else if cfg!(target_arch = "aarch64") {
    "Linux-arm64"
} else {
    "Linux-x86-64"
};

/// The system's standard plug-in folder.
pub fn standard_dir() -> PathBuf {
    if cfg!(windows) {
        let common = std::env::var_os("CommonProgramFiles").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(r"C:\Program Files\Common Files"));
        common.join("OFX").join("Plugins")
    } else if cfg!(target_os = "macos") {
        PathBuf::from("/Library/OFX/Plugins")
    } else {
        PathBuf::from("/usr/OFX/Plugins")
    }
}

/// The folders searched, in order: each of `OFX_PLUGIN_PATH` (`;` separated on Windows, `:`
/// elsewhere), then the standard folder; each once.
pub fn search_dirs(env: Option<&str>) -> Vec<PathBuf> {
    let sep = if cfg!(windows) { ';' } else { ':' };
    let mut out: Vec<PathBuf> = Vec::new();
    for d in env.unwrap_or("").split(sep).map(str::trim).filter(|s| !s.is_empty()) {
        out.push(PathBuf::from(d));
    }
    out.push(standard_dir());
    let mut seen = std::collections::HashSet::new();
    out.retain(|d| seen.insert(key(d)));
    out
}

/// Folders the application adds to the search (the bundles of its add-ons).
static ADDED: std::sync::RwLock<Vec<PathBuf>> = std::sync::RwLock::new(Vec::new());

/// Adds folders to the ones `ScanOptions::standard` searches, after `OFX_PLUGIN_PATH` and the
/// standard folder. To call before the scan starts.
pub fn add_dirs(dirs: &[PathBuf]) {
    let mut added = ADDED.write().unwrap_or_else(|p| p.into_inner());
    for d in dirs {
        if !added.iter().any(|a| key(a) == key(d)) {
            added.push(d.clone());
        }
    }
}

/// The folders `add_dirs` was given.
pub fn added_dirs() -> Vec<PathBuf> {
    ADDED.read().unwrap_or_else(|p| p.into_inner()).clone()
}

/// A path as a cache key: case-insensitive on Windows only.
fn key(p: &Path) -> String {
    let s = p.display().to_string();
    if cfg!(windows) {
        s.replace('/', "\\").to_lowercase()
    } else {
        s
    }
}

/// Every plug-in binary under `dirs`: `*.ofx` in `X.ofx.bundle/Contents/<arch>/`, bundles
/// looked for in sub-folders too (a few levels down).
pub fn find_binaries(dirs: &[PathBuf]) -> Vec<PathBuf> {
    fn walk(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
        entries.sort();
        for p in entries {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_lowercase();
            if name.ends_with(".ofx.bundle") {
                let arch = p.join("Contents").join(ARCH_DIR);
                if let Ok(rd) = std::fs::read_dir(&arch) {
                    let mut bins: Vec<PathBuf> = rd
                        .flatten()
                        .map(|e| e.path())
                        .filter(|b| b.is_file() && b.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("ofx")))
                        .collect();
                    bins.sort();
                    out.extend(bins);
                }
            } else if depth < 6 {
                walk(&p, depth + 1, out);
            }
        }
    }
    let mut out = Vec::new();
    for d in dirs {
        walk(d, 0, &mut out);
    }
    let mut seen = std::collections::HashSet::new();
    out.retain(|b| seen.insert(key(b)));
    out
}

/// One binary in the cache: its size and modification time when it was described, and what came
/// of it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CacheEntry {
    pub path: String,
    pub size: u64,
    pub mtime_ns: u128,
    /// The plug-ins it describes (empty when the binary failed as a whole).
    pub plugins: Vec<PluginDesc>,
    /// Why it, or some of its plug-ins, failed (empty when all went well).
    pub failures: Vec<Failure>,
}

/// A failure: a whole binary (`index` None) or one plug-in of it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Failure {
    pub binary: String,
    pub index: Option<usize>,
    pub id: String,
    pub reason: String,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct CacheFile {
    format: u32,
    /// The host's version that described the entries: another one describes everything again.
    host_version: String,
    entries: BTreeMap<String, CacheEntry>,
}

fn stamp(p: &Path) -> Option<(u64, u128)> {
    let m = std::fs::metadata(p).ok()?;
    let t = m.modified().ok()?.duration_since(UNIX_EPOCH).ok()?.as_nanos();
    Some((m.len(), t))
}

fn read_cache(path: &Path) -> CacheFile {
    let c: CacheFile = std::fs::read(path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    if c.format != CACHE_FORMAT || c.host_version != env!("CARGO_PKG_VERSION") {
        return CacheFile::default();
    }
    c
}

fn write_cache(path: &Path, c: &CacheFile) -> Result<(), String> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
    let body = serde_json::to_vec_pretty(c).map_err(|e| e.to_string())?;
    std::fs::write(&tmp, body).map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("{}: {e}", path.display())
    })
}

/// What the scan is given.
#[derive(Clone, Debug)]
pub struct ScanOptions {
    /// The `gear-comp-ofx-host` program.
    pub host_exe: PathBuf,
    /// The cache file (None: no cache, everything described).
    pub cache_file: Option<PathBuf>,
    /// The folders searched (`search_dirs`).
    pub dirs: Vec<PathBuf>,
    pub timeout: Duration,
}

impl ScanOptions {
    /// The usual scan: `OFX_PLUGIN_PATH`, the standard folder, then the folders the application
    /// added (`add_dirs`: its add-ons' bundles); the host beside `exe_dir`.
    pub fn standard(exe_dir: &Path, cache_file: Option<PathBuf>) -> ScanOptions {
        let mut dirs = search_dirs(std::env::var("OFX_PLUGIN_PATH").ok().as_deref());
        for d in added_dirs() {
            if !dirs.iter().any(|x| key(x) == key(&d)) {
                dirs.push(d);
            }
        }
        ScanOptions {
            host_exe: exe_dir.join(HOST_EXE),
            cache_file,
            dirs,
            timeout: DESCRIBE_TIMEOUT,
        }
    }
}

/// What a scan found.
#[derive(Clone, Debug, Default)]
pub struct ScanResult {
    /// The plug-ins described, binary by binary in the order found.
    pub plugins: Vec<PluginDesc>,
    pub failures: Vec<Failure>,
    /// Binaries found, and how many of them came from the cache.
    pub binaries: usize,
    pub from_cache: usize,
    /// A problem of the scan itself (the cache could not be written…).
    pub notes: Vec<String>,
}

/// What a timed-out run says (`is_timeout` knows it again).
const TIMEOUT_REASON: &str = "no answer within";

/// How long the pipes may stay open after the host process ended before what was read is used as is.
const PIPE_GRACE: Duration = Duration::from_secs(2);

/// Reads `pipe` on a thread into the returned buffer; `done` is signalled at its end.
fn drain(mut pipe: impl Read + Send + 'static, done: std::sync::mpsc::Sender<()>) -> std::sync::Arc<std::sync::Mutex<Vec<u8>>> {
    let buf = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = buf.clone();
    std::thread::spawn(move || {
        let mut chunk = [0u8; 16 * 1024];
        while let Ok(n) = pipe.read(&mut chunk) {
            if n == 0 {
                break;
            }
            sink.lock().unwrap_or_else(|p| p.into_inner()).extend_from_slice(&chunk[..n]);
        }
        let _ = done.send(());
    });
    buf
}

/// Whether a failure is a timeout: the plug-in may be fine and the machine only busy, so it is not
/// kept in the cache.
fn is_timeout(f: &Failure) -> bool {
    f.reason.starts_with(TIMEOUT_REASON)
}

/// The output of one host run: (exit success, stdout, stderr), or Err on a timeout / no start.
fn run_host(host: &Path, args: &[&std::ffi::OsStr], timeout: Duration) -> Result<(bool, Vec<u8>, String), String> {
    let mut cmd = Command::new(host);
    cmd.args(args).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // no console window flashing for each plug-in
        cmd.creation_flags(0x0800_0000);
    }
    let mut child = cmd.spawn().map_err(|e| format!("cannot start {}: {e}", host.display()))?;
    // the pipes are read on threads: a plug-in that writes a lot must not block on a full pipe. The
    // threads fill shared buffers and are never joined without a limit: a process the plug-in started
    // can keep a pipe open after the host is gone (or killed), and a join would wait for it forever
    let out = child.stdout.take().expect("piped");
    let err = child.stderr.take().expect("piped");
    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
    let t_out = drain(out, done_tx.clone());
    let t_err = drain(err, done_tx);
    let t0 = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break s,
            Ok(None) if t0.elapsed() > timeout => {
                let _ = child.kill();
                let _ = child.wait();
                // the reading threads are left to end by themselves (detached)
                return Err(format!("{TIMEOUT_REASON} {} s (stopped)", timeout.as_secs()));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(15)),
            Err(e) => return Err(format!("waiting for the host: {e}")),
        }
    };
    // the host has ended: its pipes close with it, unless something it started holds them; what was
    // written by then is what counts
    let end = Instant::now() + PIPE_GRACE;
    for _ in 0..2 {
        if done_rx.recv_timeout(end.saturating_duration_since(Instant::now())).is_err() {
            break;
        }
    }
    let stdout = std::mem::take(&mut *t_out.lock().unwrap_or_else(|p| p.into_inner()));
    let stderr = String::from_utf8_lossy(&std::mem::take(&mut *t_err.lock().unwrap_or_else(|p| p.into_inner()))).into_owned();
    if !status.success() {
        let why = match status.code() {
            Some(c) => format!("the plug-in's host process ended with code {c}"),
            None => "the plug-in's host process was killed".into(),
        };
        let last = stderr.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("").trim().to_string();
        return Ok((false, stdout, if last.is_empty() { why } else { format!("{why}: {last}") }));
    }
    Ok((true, stdout, stderr))
}

/// The per-plug-in failures a host run printed on its standard error (`plugin-failed` lines).
fn parse_failures(binary: &str, stderr: &str) -> Vec<Failure> {
    stderr
        .lines()
        .filter_map(|l| {
            let mut f = l.strip_prefix("plugin-failed\t")?.splitn(3, '\t');
            let index = f.next()?.parse().ok();
            Some(Failure { binary: binary.to_string(), index, id: f.next()?.to_string(), reason: f.next()?.to_string() })
        })
        .collect()
}

/// Describes one binary through the host: all of it in one run; when that run crashes, each
/// plug-in again in a run of its own, so the good ones of a binary survive a bad one.
pub fn describe_with_host(host: &Path, binary: &Path, timeout: Duration) -> CacheEntry {
    let (size, mtime_ns) = stamp(binary).unwrap_or((0, 0));
    let bin = binary.display().to_string();
    let mut entry = CacheEntry { path: bin.clone(), size, mtime_ns, plugins: Vec::new(), failures: Vec::new() };
    let whole = |reason: String| Failure { binary: bin.clone(), index: None, id: String::new(), reason };
    match run_host(host, &["--describe".as_ref(), binary.as_os_str()], timeout) {
        Ok((true, stdout, stderr)) => match serde_json::from_slice::<Vec<PluginDesc>>(&stdout) {
            Ok(v) => {
                entry.plugins = v;
                entry.failures = parse_failures(&bin, &stderr);
            }
            Err(e) => entry.failures.push(whole(format!("unreadable answer from the host: {e}"))),
        },
        Ok((false, _, reason)) | Err(reason) => {
            // a crash or a hang: plug-in by plug-in, when the binary has several
            let count = run_host(host, &["--count".as_ref(), binary.as_os_str()], timeout)
                .ok()
                .and_then(|(ok, out, _)| ok.then(|| String::from_utf8_lossy(&out).trim().parse::<usize>().ok()).flatten());
            match count {
                Some(n) if n > 1 => {
                    for i in 0..n {
                        let idx = i.to_string();
                        match run_host(host, &["--describe".as_ref(), binary.as_os_str(), "--index".as_ref(), idx.as_ref()], timeout) {
                            Ok((true, stdout, stderr)) => match serde_json::from_slice::<Vec<PluginDesc>>(&stdout) {
                                Ok(v) => {
                                    entry.plugins.extend(v);
                                    entry.failures.extend(parse_failures(&bin, &stderr));
                                }
                                Err(e) => entry.failures.push(Failure {
                                    binary: bin.clone(),
                                    index: Some(i),
                                    id: String::new(),
                                    reason: format!("unreadable answer from the host: {e}"),
                                }),
                            },
                            Ok((false, _, r)) | Err(r) => {
                                entry.failures.push(Failure { binary: bin.clone(), index: Some(i), id: String::new(), reason: r })
                            }
                        }
                    }
                }
                _ => entry.failures.push(whole(reason)),
            }
        }
    }
    entry
}

/// Scans the plug-in folders: binaries unchanged since the cache was written are taken from it,
/// the others described (several hosts at once), and the cache written again when anything
/// changed.
pub fn scan(opts: &ScanOptions) -> ScanResult {
    let mut res = ScanResult::default();
    let binaries = find_binaries(&opts.dirs);
    res.binaries = binaries.len();
    let mut cache = opts.cache_file.as_deref().map(read_cache).unwrap_or_default();
    let mut todo = Vec::new();
    let mut entries: Vec<Option<CacheEntry>> = Vec::with_capacity(binaries.len());
    for (i, b) in binaries.iter().enumerate() {
        let k = key(b);
        let hit = cache.entries.get(&k).filter(|e| stamp(b) == Some((e.size, e.mtime_ns))).cloned();
        if hit.is_some() {
            res.from_cache += 1;
        } else {
            todo.push(i);
        }
        entries.push(hit);
    }
    if !todo.is_empty() {
        if !opts.host_exe.is_file() {
            res.notes.push(format!("{} not found: the {} new or changed plug-in binaries are not described", opts.host_exe.display(), todo.len()));
            for &i in &todo {
                entries[i] = None;
            }
        } else {
            // a few hosts at once: describing is mostly waiting on the disk and the loader
            let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2).clamp(1, 8).min(todo.len());
            let next = std::sync::atomic::AtomicUsize::new(0);
            let done: std::sync::Mutex<Vec<(usize, CacheEntry)>> = std::sync::Mutex::new(Vec::new());
            std::thread::scope(|s| {
                for _ in 0..workers {
                    s.spawn(|| loop {
                        let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(&i) = todo.get(k) else { break };
                        let e = describe_with_host(&opts.host_exe, &binaries[i], opts.timeout);
                        done.lock().unwrap_or_else(|p| p.into_inner()).push((i, e));
                    });
                }
            });
            for (i, e) in done.into_inner().unwrap_or_else(|p| p.into_inner()) {
                // a timeout is reported but not kept: the next scan tries again
                if !e.failures.iter().any(is_timeout) {
                    cache.entries.insert(key(&binaries[i]), e.clone());
                }
                entries[i] = Some(e);
            }
            // binaries gone from the folders leave the cache
            let present: std::collections::HashSet<String> = binaries.iter().map(|b| key(b)).collect();
            cache.entries.retain(|k, _| present.contains(k));
            if let Some(cf) = &opts.cache_file {
                cache.format = CACHE_FORMAT;
                cache.host_version = env!("CARGO_PKG_VERSION").to_string();
                if let Err(e) = write_cache(cf, &cache) {
                    res.notes.push(format!("OFX cache not written: {e}"));
                }
            }
        }
    }
    for e in entries.into_iter().flatten() {
        res.plugins.extend(e.plugins);
        res.failures.extend(e.failures);
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dirs_from_env() {
        let sep = if cfg!(windows) { ";" } else { ":" };
        let env = format!("/a{sep} /b {sep}{sep}/a");
        let d = search_dirs(Some(&env));
        assert_eq!(d[0], PathBuf::from("/a"));
        assert_eq!(d[1], PathBuf::from("/b"));
        assert_eq!(d.len(), 3, "{d:?}");
        assert_eq!(d[2], standard_dir());
    }

    /// Folders the application adds (the bundles of its add-ons) are searched after the usual
    /// ones, each once.
    #[test]
    fn added_dirs_join_the_search() {
        let (a, b) = (PathBuf::from("/addons/one/ofx"), PathBuf::from("/addons/two"));
        add_dirs(&[a.clone(), b.clone(), a.clone()]);
        add_dirs(std::slice::from_ref(&b));
        let o = ScanOptions::standard(Path::new("/prog"), None);
        let n = o.dirs.len();
        assert_eq!(&o.dirs[n - 2..], [a, b]);
        assert!(o.dirs[..n - 2].contains(&standard_dir()));
    }

    #[test]
    fn a_host_that_leaves_a_pipe_open_does_not_hang_the_scan() {
        // the stand-in is killed while a process it started keeps the pipes open
        #[cfg(windows)]
        let (host, args): (&str, Vec<&std::ffi::OsStr>) = ("cmd.exe", vec!["/c".as_ref(), "ping -n 30 127.0.0.1".as_ref()]);
        #[cfg(not(windows))]
        let (host, args): (&str, Vec<&std::ffi::OsStr>) = ("sh", vec!["-c".as_ref(), "sleep 30 & wait".as_ref()]);
        let t = Instant::now();
        let r = run_host(Path::new(host), &args, Duration::from_millis(500));
        assert!(t.elapsed() < Duration::from_secs(10), "took {:?}", t.elapsed());
        let e = r.expect_err("timeout");
        assert!(e.starts_with(TIMEOUT_REASON), "{e}");
        assert!(is_timeout(&Failure { binary: String::new(), index: None, id: String::new(), reason: e }));
    }

    #[test]
    fn failures_parsed() {
        let f = parse_failures("x.ofx", "noise\nplugin-failed\t1\tcom.x.y\tDescribe failed (kOfxStatFailed)\n");
        assert_eq!(
            f,
            vec![Failure { binary: "x.ofx".into(), index: Some(1), id: "com.x.y".into(), reason: "Describe failed (kOfxStatFailed)".into() }]
        );
    }
}
