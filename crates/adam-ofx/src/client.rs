//! The application's side of rendering: one long-lived `gear-comp-ofx-host --serve` process per
//! plug-in binary, started on first use, its instances created as needed, the images exchanged
//! through a file both processes map (written and read in place: no copy besides the
//! application's own conversion of its pixels).
//!
//! A host process that dies (a plug-in crashed) or does not answer in time (it is stopped) makes
//! that render fail with the reason; the next render starts a new one. Nothing here ever runs
//! plug-in code.

use crate::proto::{ParamIn, Reply, Request, MARK};
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// Where the host program is and how long it may take.
#[derive(Clone, Debug)]
pub struct Config {
    pub host_exe: PathBuf,
    /// Starting the process (the binary loaded) and making an instance.
    pub start_timeout: Duration,
    /// One frame.
    pub render_timeout: Duration,
}

impl Default for Config {
    /// The host beside the running program (`GEAR_COMP_OFX_HOST` overrides it); 60 s to start, the
    /// frame's limit from `GEAR_COMP_OFX_TIMEOUT` (seconds, default 120).
    fn default() -> Config {
        let host_exe = std::env::var_os("GEAR_COMP_OFX_HOST").map(PathBuf::from).unwrap_or_else(|| {
            std::env::current_exe()
                .ok()
                .and_then(|e| e.parent().map(|d| d.join(crate::scan::HOST_EXE)))
                .unwrap_or_else(|| PathBuf::from(crate::scan::HOST_EXE))
        });
        let secs = std::env::var("GEAR_COMP_OFX_TIMEOUT").ok().and_then(|v| v.parse::<f64>().ok()).filter(|s| *s > 0.0).unwrap_or(120.0);
        Config { host_exe, start_timeout: Duration::from_secs(60), render_timeout: Duration::from_secs_f64(secs) }
    }
}

static CONFIG: Mutex<Option<Config>> = Mutex::new(None);

/// Replaces the configuration (tests; a host elsewhere).
pub fn configure(c: Config) {
    *lock(&CONFIG) = Some(c);
}

fn config() -> Config {
    lock(&CONFIG).get_or_insert_with(Config::default).clone()
}

/// A frame for a plug-in instance.
#[derive(Clone, Debug)]
pub struct Job<'a> {
    /// The plug-in binary, its plug-in's position in it, the context (short name).
    pub binary: &'a Path,
    pub index: usize,
    pub context: &'a str,
    /// The instance (one per node): made in the host process the first time.
    pub instance: u64,
    pub time: f64,
    pub scale: f64,
    /// The node's format at full resolution, and the images' size at this scale.
    pub full: (u32, u32),
    pub size: (u32, u32),
    /// Which of the instance's input clips are connected (in its order).
    pub connected: Vec<bool>,
    pub params: Vec<ParamIn>,
    pub fps: f64,
    pub range: (f64, f64),
}

/// What a render gave besides its image.
#[derive(Clone, Debug, Default)]
pub struct Done {
    pub identity: Option<String>,
    pub messages: Vec<String>,
    /// Time in the plug-in's actions (host side).
    pub plugin: Duration,
    /// From the request sent to the reply read (the plug-in's time included).
    pub round_trip: Duration,
    /// A host process was started for this render.
    pub started: bool,
}

/// The file both processes map.
struct Shm {
    path: PathBuf,
    map: memmap2::MmapMut,
}

impl Shm {
    fn new(len: u64) -> Result<Shm, String> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SERIAL: AtomicU64 = AtomicU64::new(0);
        let dir = frames_dir()?;
        static SWEPT: std::sync::Once = std::sync::Once::new();
        SWEPT.call_once(|| sweep(&dir));
        let path = dir.join(format!("{}-{}.frames", std::process::id(), SERIAL.fetch_add(1, Ordering::Relaxed)));
        let mut o = std::fs::OpenOptions::new();
        o.read(true).write(true).create(true).truncate(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            // FILE_ATTRIBUTE_TEMPORARY: kept in memory rather than written out to the disk
            o.attributes(0x100);
        }
        let f = o.open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        f.set_len(len).map_err(|e| format!("{}: {e}", path.display()))?;
        // SAFETY: a file of this process's own; the host maps it too, and each side touches it
        // only while the other waits
        let map = unsafe { memmap2::MmapMut::map_mut(&f) }.map_err(|e| format!("cannot map {}: {e}", path.display()))?;
        Ok(Shm { path, map })
    }
}

/// The folder of the frame files. On Windows, `adam-ofx` in the temporary folder. Elsewhere the
/// temporary folder is shared by every user, so the folder is one per user, made private (mode 0700)
/// and checked to be the user's own: someone else cannot read the frames, nor plant a folder or a link
/// under the name in advance.
fn frames_dir() -> Result<PathBuf, String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        // SAFETY: geteuid has no precondition
        let uid = unsafe { libc::geteuid() };
        let dir = std::env::temp_dir().join(format!("adam-ofx-{uid}"));
        match std::fs::DirBuilder::new().mode(0o700).create(&dir) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(format!("{}: {e}", dir.display())),
        }
        check_private_dir(&dir, uid)?;
        Ok(dir)
    }
    #[cfg(not(unix))]
    {
        let dir = std::env::temp_dir().join("adam-ofx");
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        Ok(dir)
    }
}

/// Whether `dir` is a real folder (not a link) owned by `uid`, that nobody else can enter.
#[cfg(unix)]
fn check_private_dir(dir: &Path, uid: u32) -> Result<(), String> {
    use std::os::unix::fs::MetadataExt;
    let m = std::fs::symlink_metadata(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    if !m.is_dir() || m.uid() != uid || m.mode() & 0o077 != 0 {
        return Err(format!("{} is not a private folder of this user", dir.display()));
    }
    Ok(())
}

/// Removes the frame files a program that ended without stopping its hosts left behind (named
/// `<process id>-<n>.frames`). Another running program's are left alone: on Windows its files
/// cannot be removed while mapped; elsewhere its process is looked for in /proc.
fn sweep(dir: &Path) {
    let me = std::process::id();
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        let Some(pid) = name.strip_suffix(".frames").and_then(|s| s.split('-').next()).and_then(|p| p.parse::<u32>().ok()) else { continue };
        if pid == me || (cfg!(unix) && Path::new("/proc").join(pid.to_string()).exists()) {
            continue;
        }
        let _ = std::fs::remove_file(e.path());
    }
}

fn remove_later(paths: &mut Vec<PathBuf>) {
    paths.retain(|p| std::fs::remove_file(p).is_err() && p.exists());
}

/// A running host process.
struct Proc {
    child: Child,
    stdin: ChildStdin,
    replies: Receiver<Option<Reply>>,
    log: Arc<Mutex<VecDeque<String>>>,
    created: HashSet<u64>,
    /// Each instance's input clips.
    inputs: HashMap<u64, Vec<String>>,
    shm: Option<Shm>,
    /// Files replaced, removed once the host no longer maps them.
    stale: Vec<PathBuf>,
}

impl Drop for Proc {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(s) = self.shm.take() {
            let p = s.path.clone();
            drop(s);
            self.stale.push(p);
        }
        remove_later(&mut self.stale);
    }
}

const LOG_LINES: usize = 200;

impl Proc {
    fn start(binary: &Path, cfg: &Config) -> Result<Proc, String> {
        let mut cmd = Command::new(&cfg.host_exe);
        cmd.arg("--serve").arg(binary).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            // CREATE_NO_WINDOW
            cmd.creation_flags(0x0800_0000);
        }
        let mut child = cmd.spawn().map_err(|e| format!("cannot start {}: {e}", cfg.host_exe.display()))?;
        let stdin = child.stdin.take().ok_or("no pipe to the host")?;
        let stdout = child.stdout.take().ok_or("no pipe from the host")?;
        let stderr = child.stderr.take().ok_or("no pipe from the host")?;
        let log: Arc<Mutex<VecDeque<String>>> = Arc::new(Mutex::new(VecDeque::new()));
        let push = |log: &Arc<Mutex<VecDeque<String>>>, l: String| {
            let mut q = lock(log);
            if q.len() >= LOG_LINES {
                q.pop_front();
            }
            q.push_back(l);
        };
        let (tx, rx) = std::sync::mpsc::channel();
        {
            let log = log.clone();
            std::thread::Builder::new()
                .name("ofx-host-out".into())
                .spawn(move || {
                    for line in BufReader::new(stdout).lines() {
                        let Ok(line) = line else { break };
                        match line.find(MARK) {
                            Some(at) => {
                                let before = &line[..at];
                                if !before.trim().is_empty() {
                                    push(&log, before.to_string());
                                }
                                let reply = serde_json::from_str::<Reply>(&line[at + MARK.len()..])
                                    .unwrap_or_else(|e| Reply::error(format!("unreadable reply: {e}")));
                                if tx.send(Some(reply)).is_err() {
                                    break;
                                }
                            }
                            None => push(&log, line),
                        }
                    }
                    let _ = tx.send(None);
                })
                .map_err(|e| e.to_string())?;
        }
        {
            let log = log.clone();
            std::thread::Builder::new()
                .name("ofx-host-err".into())
                .spawn(move || {
                    for line in BufReader::new(stderr).lines() {
                        let Ok(line) = line else { break };
                        push(&log, line);
                    }
                })
                .map_err(|e| e.to_string())?;
        }
        let mut p = Proc { child, stdin, replies: rx, log, created: HashSet::new(), inputs: HashMap::new(), shm: None, stale: Vec::new() };
        // the binary loaded: its first reply
        let r = p.wait(cfg.start_timeout)?;
        if !r.ok {
            return Err(r.error);
        }
        Ok(p)
    }

    /// The last lines the process printed (its plug-ins' messages, its own errors).
    fn last_log(&self, n: usize) -> String {
        let q = lock(&self.log);
        q.iter().rev().filter(|l| !l.trim().is_empty()).take(n).cloned().collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join(" | ")
    }

    fn send(&mut self, r: &Request) -> Result<(), String> {
        let mut line = serde_json::to_string(r).map_err(|e| e.to_string())?;
        line.push('\n');
        self.stdin.write_all(line.as_bytes()).and_then(|_| self.stdin.flush()).map_err(|_| self.ended())
    }

    /// Why the process is gone (it is waited for a moment).
    fn ended(&mut self) -> String {
        let t0 = Instant::now();
        let status = loop {
            match self.child.try_wait() {
                Ok(Some(s)) => break Some(s),
                Ok(None) if t0.elapsed() < Duration::from_secs(2) => std::thread::sleep(Duration::from_millis(10)),
                _ => break None,
            }
        };
        // the pipes' last lines
        std::thread::sleep(Duration::from_millis(30));
        let why = match status.and_then(|s| s.code()) {
            Some(c) => format!("the plug-in's process ended (code {c}, {c:#x}): the plug-in crashed"),
            None => "the plug-in's process ended: the plug-in crashed".to_string(),
        };
        let last = self.last_log(3);
        if last.is_empty() {
            why
        } else {
            format!("{why}; last output: {last}")
        }
    }

    fn wait(&mut self, timeout: Duration) -> Result<Reply, String> {
        match self.replies.recv_timeout(timeout) {
            Ok(Some(r)) => Ok(r),
            Ok(None) | Err(RecvTimeoutError::Disconnected) => Err(self.ended()),
            Err(RecvTimeoutError::Timeout) => {
                let _ = self.child.kill();
                Err(format!("the plug-in did not answer within {:.0} s: its process was stopped", timeout.as_secs_f64()))
            }
        }
    }

    fn ask(&mut self, r: &Request, timeout: Duration) -> Result<Reply, String> {
        self.send(r)?;
        self.wait(timeout)
    }
}

/// One slot per binary: its process, when running.
type Slot = Arc<Mutex<Option<Proc>>>;

static HOSTS: Mutex<Option<HashMap<PathBuf, Slot>>> = Mutex::new(None);

fn slot(binary: &Path) -> Slot {
    lock(&HOSTS).get_or_insert_with(HashMap::new).entry(binary.to_path_buf()).or_default().clone()
}

/// Bytes per image, rounded up to whole pages (each image starts on one).
fn image_bytes(size: (u32, u32)) -> u64 {
    let b = size.0 as u64 * size.1 as u64 * 16;
    b.div_ceil(4096) * 4096
}

/// Renders a frame. `fill(i, pixels)` writes connected input `i` (RGBA, `job.size`, rows bottom
/// to top) straight into the shared file; `read(pixels)` reads the output from it.
pub fn render(job: &Job, mut fill: impl FnMut(usize, &mut [f32]), read: impl FnOnce(&[f32])) -> Result<Done, String> {
    thread_local! {
        /// The binaries this thread is rendering with: `fill` asking for another frame of one of
        /// them would wait for itself.
        static BUSY: std::cell::RefCell<Vec<PathBuf>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    if BUSY.with(|b| b.borrow().iter().any(|p| p == job.binary)) {
        return Err("this plug-in's process is busy with the frame that needs this one".into());
    }
    BUSY.with(|b| b.borrow_mut().push(job.binary.to_path_buf()));
    struct Leave<'a>(&'a Path);
    impl Drop for Leave<'_> {
        fn drop(&mut self) {
            BUSY.with(|b| {
                let mut b = b.borrow_mut();
                if let Some(i) = b.iter().rposition(|p| p == self.0) {
                    b.remove(i);
                }
            });
        }
    }
    let _leave = Leave(job.binary);
    let cfg = config();
    let slot = slot(job.binary);
    let mut guard = lock(&slot);
    let mut started = false;
    if guard.as_mut().is_some_and(|p| matches!(p.child.try_wait(), Ok(Some(_)) | Err(_))) {
        *guard = None;
    }
    if guard.is_none() {
        *guard = Some(Proc::start(job.binary, &cfg)?);
        started = true;
    }
    let result = render_in(guard.as_mut().expect("started"), job, &cfg, &mut fill, read);
    if result.is_err() {
        // a process that crashed or was stopped is not reused (dropping it ends it)
        *guard = None;
    }
    match result {
        Ok(Ok(mut d)) => {
            d.started = started;
            Ok(d)
        }
        Ok(Err(e)) | Err(e) => Err(e),
    }
}

/// Ok(Err): the plug-in refused the frame (the process is fine); Err: the process failed.
fn render_in(
    p: &mut Proc,
    job: &Job,
    cfg: &Config,
    fill: &mut dyn FnMut(usize, &mut [f32]),
    read: impl FnOnce(&[f32]),
) -> Result<Result<Done, String>, String> {
    if !p.created.contains(&job.instance) {
        let r = p.ask(
            &Request::Create {
                instance: job.instance,
                index: job.index,
                context: job.context.to_string(),
                project: [job.full.0 as f64, job.full.1 as f64],
                fps: job.fps,
                range: [job.range.0, job.range.1],
            },
            cfg.start_timeout,
        )?;
        if !r.ok {
            return Ok(Err(r.error));
        }
        p.created.insert(job.instance);
        p.inputs.insert(job.instance, r.inputs);
    }
    let connected: Vec<bool> = job.connected.clone();
    let per = image_bytes(job.size);
    let n_in = connected.iter().filter(|c| **c).count() as u64;
    let need = per * (n_in + 1);
    if p.shm.as_ref().is_none_or(|s| (s.map.len() as u64) < need) {
        if let Some(old) = p.shm.take() {
            let path = old.path.clone();
            drop(old);
            p.stale.push(path);
        }
        p.shm = Some(Shm::new(need).map_err(|e| format!("shared image file: {e}"))?);
    }
    let shm = p.shm.as_mut().expect("made");
    let floats = job.size.0 as usize * job.size.1 as usize * 4;
    let mut offsets = Vec::with_capacity(connected.len());
    let mut next = 0u64;
    for (i, on) in connected.iter().enumerate() {
        if *on {
            let bytes = &mut shm.map[next as usize..next as usize + floats * 4];
            // SAFETY: the mapping is page-aligned and `next` a multiple of the page size
            let px = unsafe { std::slice::from_raw_parts_mut(bytes.as_mut_ptr() as *mut f32, floats) };
            fill(i, px);
            offsets.push(Some(next));
            next += per;
        } else {
            offsets.push(None);
        }
    }
    let output = next;
    let req = crate::proto::RenderRequest {
        instance: job.instance,
        time: job.time,
        scale: job.scale,
        full: [job.full.0, job.full.1],
        size: [job.size.0, job.size.1],
        shm: shm.path.to_string_lossy().into_owned(),
        shm_len: shm.map.len() as u64,
        inputs: offsets,
        output,
        params: job.params.clone(),
    };
    let t0 = Instant::now();
    let r = p.ask(&Request::Render(req), cfg.render_timeout)?;
    let round_trip = t0.elapsed();
    // the host maps the current file now: the replaced ones can go
    remove_later(&mut p.stale);
    if !r.ok {
        return Ok(Err(r.error));
    }
    let shm = p.shm.as_ref().expect("made");
    let bytes = &shm.map[output as usize..output as usize + floats * 4];
    // SAFETY: page-aligned, whole floats
    read(unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, floats) });
    Ok(Ok(Done { identity: r.identity, messages: r.messages, plugin: Duration::from_secs_f64(r.ms.max(0.0) / 1e3), round_trip, started: false }))
}

/// The input clips of an instance, once made (None before its first render).
pub fn instance_inputs(binary: &Path, instance: u64) -> Option<Vec<String>> {
    let slot = slot(binary);
    let g = lock(&slot);
    g.as_ref().and_then(|p| p.inputs.get(&instance).cloned())
}

/// Destroys the instances not in `live`, in every running host (nodes deleted).
pub fn retain_instances(live: &HashSet<u64>) {
    let slots: Vec<Slot> = lock(&HOSTS).as_ref().map(|m| m.values().cloned().collect()).unwrap_or_default();
    for s in slots {
        // a host busy rendering is left for next time
        let Ok(mut g) = s.try_lock() else { continue };
        let Some(p) = g.as_mut() else { continue };
        let gone: Vec<u64> = p.created.iter().copied().filter(|i| !live.contains(i)).collect();
        for i in gone {
            p.created.remove(&i);
            p.inputs.remove(&i);
            if p.ask(&Request::Destroy { instance: i }, Duration::from_secs(10)).is_err() {
                *g = None;
                break;
            }
        }
    }
}

/// Stops every host process (the application quits; tests).
pub fn shutdown() {
    let slots: Vec<Slot> = lock(&HOSTS).take().map(|m| m.into_values().collect()).unwrap_or_default();
    for s in slots {
        let mut g = lock(&s);
        if let Some(p) = g.as_mut() {
            let _ = p.send(&Request::Quit);
        }
        *g = None;
    }
}

/// Stops the host process of `binary`, if one runs.
pub fn stop(binary: &Path) {
    let slot = slot(binary);
    let mut g = lock(&slot);
    if let Some(p) = g.as_mut() {
        let _ = p.send(&Request::Quit);
    }
    *g = None;
}

/// Whether a host process runs for `binary` (tests).
pub fn is_running(binary: &Path) -> bool {
    let slot = slot(binary);
    let mut g = lock(&slot);
    g.as_mut().is_some_and(|p| matches!(p.child.try_wait(), Ok(None)))
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn the_frames_folder_must_be_private_and_the_users_own() {
        let base = std::env::temp_dir().join(format!("adam_ofx_dir_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let uid = unsafe { libc::geteuid() };
        let ok = base.join("ok");
        std::fs::create_dir(&ok).unwrap();
        std::fs::set_permissions(&ok, std::fs::Permissions::from_mode(0o700)).unwrap();
        assert!(check_private_dir(&ok, uid).is_ok());
        // readable by others, or someone else's: refused
        std::fs::set_permissions(&ok, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(check_private_dir(&ok, uid).is_err());
        std::fs::set_permissions(&ok, std::fs::Permissions::from_mode(0o700)).unwrap();
        assert!(check_private_dir(&ok, uid.wrapping_add(1)).is_err());
        // a link planted under the name: refused
        let link = base.join("link");
        std::os::unix::fs::symlink(&ok, &link).unwrap();
        assert!(check_private_dir(&link, uid).is_err());
        let _ = std::fs::remove_dir_all(&base);
    }
}
