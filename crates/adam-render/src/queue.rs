//! Render queue worker (`gear-comp --worker <queue>`, docs/render-queue.md): watches a folder on
//! shared storage, takes its jobs one at a time by an atomic rename (one worker wins), renders
//! each on the card it chose and keeps the job's status and the worker's own file up to date.
//! Nobody needs to be at the render machine.
//!
//! Each job is rendered by a child `gear-comp` process with the options its command line would
//! get, not in this process: the OCIO config is set once per process (a job's `--ocio` would
//! otherwise be refused after the first job), `--frame-timeout` ends the process it stalls in,
//! a lost device or a crash ends one job instead of the worker, and the card's memory goes back
//! to the driver between jobs, so the free memory the next choice reads is true. The child's
//! `--json` lines give the frames as they are written; a `--stop-file` stops it between frames.
//!
//! v1: one job at a time per worker process, on the card chosen for that job.

use adam_engine::farm_queue::{self as fq, Job, Status};
use std::io::{BufRead, BufReader, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

// ------------------------------------------------------------------ cards --

/// One card as nvidia-smi lists it.
#[derive(Clone, Debug, PartialEq)]
pub struct SmiCard {
    pub index: usize,
    pub name: String,
    pub total_mb: u64,
    pub free_mb: u64,
    /// `00000000:01:00.0`; empty when not asked for.
    pub bus_id: String,
}

/// The nvidia-smi query: the columns `parse_smi_csv` reads.
const SMI_QUERY: &str = "--query-gpu=index,name,memory.total,memory.free,pci.bus_id";

/// nvidia-smi's `--format=csv,noheader,nounits` lines (index, name, total MB, free MB and,
/// when asked, the PCI bus id). A line it could not fill (`[N/A]`) is left out.
pub fn parse_smi_csv(text: &str) -> Vec<SmiCard> {
    text.lines()
        .filter_map(|l| {
            let f: Vec<&str> = l.split(',').map(str::trim).collect();
            if f.len() < 4 {
                return None;
            }
            Some(SmiCard {
                index: f[0].parse().ok()?,
                name: f[1].to_string(),
                total_mb: f[2].parse().ok()?,
                free_mb: f[3].parse().ok()?,
                bus_id: f.get(4).map(|s| s.to_string()).unwrap_or_default(),
            })
        })
        .collect()
}

/// The NVIDIA cards and their free memory now, when nvidia-smi is there (it comes with the driver).
pub fn nvidia_smi() -> Option<Vec<SmiCard>> {
    let mut cmd = Command::new("nvidia-smi");
    cmd.args([SMI_QUERY, "--format=csv,noheader,nounits"]).stdin(Stdio::null()).stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // no console window flashing on a render machine's desktop
        cmd.creation_flags(0x0800_0000);
    }
    let out = cmd.output().ok().filter(|o| o.status.success())?;
    Some(parse_smi_csv(&String::from_utf8_lossy(&out.stdout)))
}

/// A graphics adapter as wgpu lists it: its position there is the number `--gpu` takes.
#[derive(Clone, Debug, PartialEq)]
pub struct Adapter {
    pub name: String,
    pub backend: String,
    /// The PCI bus id wgpu gives (`0000:01:00.0`), empty when it gives none.
    pub bus_id: String,
    /// Computes on the processor (lavapipe, WARP): not a card for the queue.
    pub cpu: bool,
}

/// A card the worker may render on.
#[derive(Clone, Debug, PartialEq)]
pub struct Card {
    /// Its number for `--gpu` (`--list-gpus`), which the worker's file and a job's `device` use.
    pub index: usize,
    pub name: String,
    /// None: unknown (no nvidia-smi, or not an NVIDIA card); the card is then taken as free.
    pub total_mb: Option<u64>,
    pub free_mb: Option<u64>,
    /// nvidia-smi's index of the same card, to read its free memory again.
    pub smi: Option<usize>,
}

/// (bus, device, function) of a PCI bus id, whatever the width of its domain.
fn bus_key(id: &str) -> Option<(u32, u32, u32)> {
    let parts: Vec<&str> = id.trim().split(':').collect();
    if parts.len() < 2 {
        return None;
    }
    let (dev, func) = parts[parts.len() - 1].split_once('.')?;
    let hex = |s: &str| u32::from_str_radix(s, 16).ok();
    Some((hex(parts[parts.len() - 2])?, hex(dev)?, hex(func)?))
}

/// The cards among wgpu's adapters, each matched with its nvidia-smi line.
///
/// wgpu's order (what `--gpu N` uses) is not nvidia-smi's, and wgpu lists a card once per
/// backend (Vulkan and DX12 on Windows). So: of the adapters that share a name, those of the
/// first backend listed for that name are kept, one per physical card, and the others dropped
/// (the kept adapter's number is the one `--gpu` gets). A kept adapter is matched with the
/// nvidia-smi card on the same PCI bus when wgpu gives a bus id no other kept adapter shares (DX12
/// gives identical cards the first one's id, Vulkan their own); otherwise by name, the k-th
/// adapter of a name with the k-th nvidia-smi card of that name. Without a match its memory is
/// unknown.
pub fn match_cards(adapters: &[Adapter], smi: &[SmiCard]) -> Vec<Card> {
    let same = |a: &str, b: &str| a.trim().eq_ignore_ascii_case(b.trim());
    let mut kept: Vec<usize> = Vec::new();
    for (i, a) in adapters.iter().enumerate() {
        if a.cpu {
            continue;
        }
        let first_backend = adapters.iter().find(|b| !b.cpu && same(&b.name, &a.name)).map(|b| b.backend.as_str());
        if first_backend == Some(a.backend.as_str()) {
            kept.push(i);
        }
    }
    let mut used = vec![false; smi.len()];
    let mut out = Vec::new();
    for &i in &kept {
        let a = &adapters[i];
        let key = bus_key(&a.bus_id);
        let unique = key.is_some() && kept.iter().filter(|&&j| bus_key(&adapters[j].bus_id) == key).count() == 1;
        let by_bus = if unique { smi.iter().position(|s| bus_key(&s.bus_id) == key).filter(|&k| !used[k]) } else { None };
        let found = by_bus.or_else(|| smi.iter().enumerate().position(|(k, s)| !used[k] && same(&s.name, &a.name)));
        if let Some(k) = found {
            used[k] = true;
        }
        let s = found.map(|k| &smi[k]);
        out.push(Card { index: i, name: a.name.clone(), total_mb: s.map(|s| s.total_mb), free_mb: s.map(|s| s.free_mb), smi: s.map(|s| s.index) });
    }
    out
}

/// The free memory of `cards` read again from nvidia-smi's lines.
pub fn refresh(cards: &mut [Card], smi: &[SmiCard]) {
    for c in cards.iter_mut() {
        if let Some(s) = c.smi.and_then(|k| smi.iter().find(|s| s.index == k)) {
            c.total_mb = Some(s.total_mb);
            c.free_mb = Some(s.free_mb);
        }
    }
}

/// This machine's adapters, in `--gpu` order.
pub fn adapters() -> Vec<Adapter> {
    crate::gpu_adapters()
        .iter()
        .map(|a| {
            let i = a.get_info();
            Adapter {
                name: i.name.clone(),
                backend: format!("{:?}", i.backend),
                bus_id: i.device_pci_bus_id.clone(),
                cpu: adam_engine::soft_gpu::is_cpu(&i) || adam_engine::soft_gpu::is_warp(&i),
            }
        })
        .collect()
}

/// The first card a job may start on: `device` (None: any) among those not `busy`, with at
/// least `min_free_mb` free (a card whose memory is unknown counts as free). None: the job waits.
pub fn choose_card(cards: &[Card], device: Option<usize>, min_free_mb: u64, busy: &[usize]) -> Option<usize> {
    cards
        .iter()
        .filter(|c| !busy.contains(&c.index) && device.is_none_or(|d| d == c.index))
        .find(|c| c.free_mb.is_none_or(|f| f >= min_free_mb))
        .map(|c| c.index)
}

/// The free memory a job needs on its card: its `min_free_mb`, else the tile pool its render
/// reserves (`--pool` in its args, else the default).
pub fn min_free_of(job: &Job) -> u64 {
    job.min_free_mb.unwrap_or_else(|| fq::arg_value(&job.args, "--pool").and_then(|v| v.trim().parse().ok()).unwrap_or(crate::DEFAULT_POOL_MB))
}

/// The cards of this machine with their memory now, limited to `gpus` when given: what the
/// worker reads before each choice and for its file.
pub fn local_cards(gpus: Option<Vec<usize>>) -> impl Fn() -> Vec<Card> + Send + Sync {
    let all = match_cards(&adapters(), &nvidia_smi().unwrap_or_default());
    let base: Vec<Card> = all.into_iter().filter(|c| gpus.as_ref().is_none_or(|g| g.contains(&c.index))).collect();
    move || {
        let mut cards = base.clone();
        if let Some(smi) = nvidia_smi() {
            refresh(&mut cards, &smi);
        }
        cards
    }
}

// ------------------------------------------------------------- rendering --

/// What renders a job: a child gear-comp (`ChildRender`), or a stand-in in tests.
pub trait Render: Send {
    /// Renders with gear-comp's `args`, each line of its output handed to `line`; returns its
    /// exit code. `interrupt` counts the Ctrl+C presses: at the first, `stop_file` is made (the
    /// render stops after its frame); at the second the render is ended at once (an error).
    fn render(&mut self, args: &[String], line: &mut dyn FnMut(&str), interrupt: &AtomicU8, stop_file: &Path) -> Result<i32, String>;
}

/// A job rendered by a `gear-comp` process.
pub struct ChildRender {
    pub exe: PathBuf,
}

impl Render for ChildRender {
    fn render(&mut self, args: &[String], line: &mut dyn FnMut(&str), interrupt: &AtomicU8, stop_file: &Path) -> Result<i32, String> {
        let mut cmd = Command::new(&self.exe);
        cmd.args(args).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
        // its own process group: a Ctrl+C in the worker's console reaches the worker only,
        // which lets the frame in progress finish
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000 | 0x0000_0200); // CREATE_NO_WINDOW, CREATE_NEW_PROCESS_GROUP
        }
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        let mut child = cmd.spawn().map_err(|e| format!("cannot start {}: {e}", self.exe.display()))?;
        let (tx, rx) = std::sync::mpsc::channel::<String>();
        if let Some(out) = child.stdout.take() {
            std::thread::spawn(move || each_line(out, |l| drop(tx.send(l.to_string()))));
        }
        // its warnings and errors go to the worker's console as they come
        if let Some(err) = child.stderr.take() {
            std::thread::spawn(move || each_line(err, |l| say(&format!("  {l}"))));
        }
        let mut stop_made = false;
        loop {
            match rx.recv_timeout(Duration::from_millis(200)) {
                Ok(l) => line(&l),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            }
            let n = interrupt.load(Ordering::SeqCst);
            if n >= 1 && !stop_made {
                stop_made = true;
                let _ = fq::write_atomic(stop_file, b"");
            }
            if n >= 2 {
                let _ = child.kill();
                let _ = child.wait();
                return Err("stopped at once (Ctrl+C twice)".into());
            }
        }
        let st = child.wait().map_err(|e| e.to_string())?;
        st.code().ok_or_else(|| "gear-comp was ended by a signal".to_string())
    }
}

/// Each line of `r`, invalid UTF-8 replaced (a file name in another code page).
fn each_line(r: impl std::io::Read, mut f: impl FnMut(&str)) {
    let mut r = BufReader::new(r);
    let mut buf = Vec::new();
    while r.read_until(b'\n', &mut buf).is_ok_and(|n| n > 0) {
        f(String::from_utf8_lossy(&buf).trim_end());
        buf.clear();
    }
}

/// A line on the worker's console (never a panic when the console is gone).
fn say(text: &str) {
    let mut o = std::io::stdout().lock();
    let _ = writeln!(o, "{} {text}", fq::now());
}

// ----------------------------------------------------------------- worker --

/// What a worker shares with its heartbeat thread.
#[derive(Clone)]
struct Beat {
    queue: PathBuf,
    machine: String,
    cards: Arc<dyn Fn() -> Vec<Card> + Send + Sync>,
    /// The status of the job being rendered.
    job: Arc<Mutex<Option<Status>>>,
}

impl Beat {
    fn write_worker(&self, cards: &[Card]) {
        let job = self.job.lock().unwrap_or_else(PoisonError::into_inner).clone();
        let id = job.as_ref().map(|s| s.id.clone());
        let devices = cards
            .iter()
            .map(|c| fq::DeviceEntry {
                index: c.index as u64,
                name: c.name.clone(),
                total_mb: c.total_mb,
                free_mb: c.free_mb,
                job: job.as_ref().filter(|s| s.device == Some(c.index as u64)).map(|s| s.id.clone()),
            })
            .collect();
        let w = fq::WorkerFile { version: fq::VERSION, machine: self.machine.clone(), updated: fq::now(), job: id, devices };
        if let Err(e) = fq::write_json(&self.queue.join(fq::WORKERS).join(format!("{}.json", self.machine)), &w) {
            say(&format!("workers/{}.json: {e}", self.machine));
        }
    }

    /// The job's status changed by `f`, its `updated` now, and written (under the lock: the
    /// heartbeat and the frames never write it at the same time).
    fn update(&self, f: impl FnOnce(&mut Status)) {
        let mut g = self.job.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(st) = g.as_mut() {
            f(st);
            st.updated = fq::now();
            if let Err(e) = fq::write_json(&fq::status_path(&self.queue, &st.id), st) {
                say(&format!("status/{}.json: {e}", st.id));
            }
        }
    }
}

/// What one look at the queue did.
#[derive(Clone, Debug, PartialEq)]
pub enum Step {
    /// Nothing to take (or no card free for what waits).
    Idle,
    /// A job was taken and ended in this state (`done`, `failed`, `cancelled`, `queued` when
    /// handed back after a Ctrl+C).
    Processed { id: String, state: String },
    /// Stopped at once (a second Ctrl+C): the job stays in `running/` for a later resume.
    Interrupted { id: String },
}

/// Where a job is taken from.
#[derive(Clone, Copy, PartialEq)]
enum Origin {
    /// `running/<this machine>/`: a run of this worker that ended hard.
    Mine,
    Todo,
    /// `running/<another machine>/` with a stale status.
    Stale,
}

/// A worker of one queue.
pub struct Worker {
    pub queue: PathBuf,
    pub machine: String,
    /// How often `todo/` is looked at when idle.
    pub poll: Duration,
    /// How often the worker's file and a running job's status are rewritten at least.
    pub heartbeat: Duration,
    /// A running job of another machine whose status is older than this is taken over.
    pub stale_secs: i64,
    pub interrupt: &'static AtomicU8,
    renderer: Box<dyn Render>,
    beat: Beat,
}

/// The job file's place in this worker's `running/` folder.
fn mine_path(queue: &Path, machine: &str, id: &str) -> PathBuf {
    queue.join(fq::RUNNING).join(machine).join(format!("{id}.json"))
}

/// Takes the job file `from` into `running/<machine>/` by an atomic rename: of several workers
/// trying at once, one wins; the others see the file gone. The job's new place, when won. The
/// file's time is then the moment it was taken (`is_stale` counts from it until the winner's
/// first status is written).
pub fn take(queue: &Path, from: &Path, machine: &str) -> Option<PathBuf> {
    let dest = mine_path(queue, machine, &fq::id_of(from));
    std::fs::create_dir_all(dest.parent()?).ok()?;
    rename_alone(from, &dest).ok().map(|_| dest)
}

/// A rename only one of several racing workers can make. On Windows a rename opens the file,
/// then renames what that handle points to: a worker that opened the job just before another
/// moved it would move it again, out of the winner's folder, and both would render it. So the
/// file is opened with no sharing at all (whoever opens it second fails, whichever program or
/// machine it is) and renamed through that handle, never over an existing file.
#[cfg(windows)]
fn rename_alone(from: &Path, to: &Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::AsRawHandle;
    extern "system" {
        fn SetFileInformationByHandle(file: *mut std::ffi::c_void, class: i32, info: *const std::ffi::c_void, size: u32) -> i32;
    }
    const DELETE: u32 = 0x0001_0000;
    const FILE_WRITE_ATTRIBUTES: u32 = 0x0100;
    const FILE_RENAME_INFO: i32 = 3;
    let open = |access: u32| std::fs::OpenOptions::new().access_mode(access).share_mode(0).open(from);
    // (its time set through the same handle, where the folder allows it: no one else has the file)
    let file = open(DELETE | FILE_WRITE_ATTRIBUTES).or_else(|_| open(DELETE))?;
    let _ = file.set_modified(std::time::SystemTime::now());
    // the target as a verbatim path (\\?\C:\… or \\?\UNC\server\share\…), as the standard rename does
    let abs: Vec<u16> = std::path::absolute(to)?.as_os_str().encode_wide().collect();
    let slash = |c: u16| c == b'\\' as u16 || c == b'/' as u16;
    let mut name: Vec<u16> = Vec::new();
    if abs.len() >= 4 && abs[..4] == [92, 92, 63, 92] {
        name.extend(&abs);
    } else if abs.len() >= 2 && slash(abs[0]) && slash(abs[1]) {
        name.extend(r"\\?\UNC\".encode_utf16());
        name.extend(&abs[2..]);
    } else {
        name.extend(r"\\?\".encode_utf16());
        name.extend(&abs);
    }
    // FILE_RENAME_INFO: ReplaceIfExists (in a 4-byte union), RootDirectory, FileNameLength (bytes),
    // then the name; laid out by hand as the name has no fixed length
    let word = std::mem::size_of::<usize>();
    let name_at = 2 * word + 4;
    let size = (name_at + (name.len() + 1) * 2).max(3 * word + 8);
    let mut buf = vec![0u64; size.div_ceil(8)];
    let bytes = buf.as_mut_ptr() as *mut u8;
    // SAFETY: every write is inside `buf` (size bytes at least), at the offsets of the C struct
    unsafe {
        std::ptr::write_unaligned(bytes as *mut u32, 0);
        std::ptr::write_unaligned(bytes.add(word) as *mut usize, 0);
        std::ptr::write_unaligned(bytes.add(2 * word) as *mut u32, (name.len() * 2) as u32);
        std::ptr::copy_nonoverlapping(name.as_ptr() as *const u8, bytes.add(name_at), name.len() * 2);
    }
    // SAFETY: a valid handle opened with DELETE access, and the struct above
    let ok = unsafe { SetFileInformationByHandle(file.as_raw_handle() as *mut _, FILE_RENAME_INFO, buf.as_ptr() as *const _, size as u32) };
    if ok != 0 {
        return Ok(());
    }
    let err = std::io::Error::last_os_error();
    // a file system that does not rename through a handle: the ordinary rename
    if matches!(err.raw_os_error(), Some(50) | Some(87)) {
        drop(file);
        return std::fs::rename(from, to);
    }
    Err(err)
}

/// Elsewhere a rename names its file by path: of two at once, the second finds it gone.
#[cfg(not(windows))]
fn rename_alone(from: &Path, to: &Path) -> std::io::Result<()> {
    if to.exists() {
        return Err(std::io::ErrorKind::AlreadyExists.into());
    }
    let _ = std::fs::File::open(from).and_then(|f| f.set_modified(std::time::SystemTime::now()));
    std::fs::rename(from, to)
}

/// Are two machine names one folder of the queue? On Windows a folder's name has no case and
/// loses the dots it ends with (`render-01.` is `render-01`).
fn same_machine(a: &str, b: &str) -> bool {
    a.trim_end_matches('.').eq_ignore_ascii_case(b.trim_end_matches('.'))
}

/// Is a running job's status older than `stale_secs`? Without a status of this run (none that
/// reads, or one from before: `queued` by who sent the job, `running` by the machine it was taken
/// over from), the job file's own time counts, the moment it was taken (`take`): a worker looking
/// between another's take and its first status took the job as well, and both rendered it.
fn is_stale(queue: &Path, file: &Path, stale_secs: i64) -> bool {
    let id = fq::id_of(file);
    let holder = file.parent().and_then(Path::file_name).map(|m| m.to_string_lossy().to_string()).unwrap_or_default();
    let of_this_run = |s: &Status| s.state == fq::STATE_RUNNING && same_machine(&s.machine, &holder);
    let updated = fq::status(queue, &id).filter(of_this_run).and_then(|s| fq::parse_utc(&s.updated)).or_else(|| {
        let m = std::fs::metadata(file).and_then(|m| m.modified()).ok()?;
        m.duration_since(std::time::UNIX_EPOCH).ok().map(|d| d.as_secs() as i64)
    });
    updated.is_none_or(|t| fq::now_secs() - t > stale_secs)
}

/// The machine a path reaches, when it is a network path this worker does not trust (the share
/// table, `GEAR_COMP_TRUSTED_HOSTS`, the queue's own machine): a job may not make it go there.
fn untrusted_host(path: &str) -> Option<String> {
    adam_engine::paths::blocked_host(&adam_engine::paths::guard_network(path.replace('\\', "/"), &adam_engine::paths::trusted_hosts(), cfg!(windows)))
}

/// Why a job is refused (then moved to `failed/` with that reason), or the scene as this
/// machine opens it.
pub fn check_job(job: &Job) -> Result<PathBuf, String> {
    if job.app != fq::APP {
        return Err(format!("a job for \"{}\": this worker renders {} jobs", job.app, fq::APP));
    }
    fq::check_args(&job.args)?;
    job.device.index()?;
    if let Some(ocio) = fq::arg_value(&job.args, "--ocio") {
        if let Some(h) = untrusted_host(&ocio) {
            return Err(format!("--ocio is on machine {h}, which this worker does not trust (GEAR_COMP_TRUSTED_HOSTS, or the share table)"));
        }
    }
    if job.scene.trim().is_empty() {
        return Err("the job has no scene".into());
    }
    let scene = adam_engine::paths::resolve(&job.scene, None);
    if let Some(h) = adam_engine::paths::blocked_host(&scene) {
        return Err(format!("the scene is on machine {h}, which this worker does not trust (GEAR_COMP_TRUSTED_HOSTS, or the share table)"));
    }
    let p = PathBuf::from(&scene);
    if !p.is_file() {
        return Err(format!("scene not found from this machine: {}", job.scene));
    }
    Ok(p)
}

/// gear-comp's arguments for a job: what its command line would be, on card `card`, and its
/// stop files. `written`: for a job resumed, the list of the files it had already written, whose
/// frames are left. Any other file on disk is rendered again: a shot corrected and sent again to
/// the same folder must not keep its old frames (unless the job says `--skip-existing`). What
/// comes from the job is given as `--flag=value`: a value is never read as another flag.
pub fn job_args(job: &Job, scene: &Path, card: usize, stop_files: &[PathBuf], written: Option<&Path>) -> Vec<String> {
    let mut a = vec!["--scene".to_string(), scene.to_string_lossy().to_string()];
    for w in &job.outputs {
        a.push(format!("--write={w}"));
    }
    if !job.frames.trim().is_empty() {
        a.push(format!("--frames={}", job.frames.trim()));
    }
    a.extend(["--gpu".to_string(), card.to_string(), "--json".into()]);
    if let Some(f) = written {
        a.extend(["--written-list".to_string(), f.to_string_lossy().to_string()]);
    }
    for f in stop_files {
        a.extend(["--stop-file".to_string(), f.to_string_lossy().to_string()]);
    }
    a.extend(fq::joined_args(&job.args));
    a
}

impl Worker {
    pub fn new(
        queue: PathBuf,
        machine: String,
        cards: Arc<dyn Fn() -> Vec<Card> + Send + Sync>,
        renderer: Box<dyn Render>,
        interrupt: &'static AtomicU8,
    ) -> Worker {
        let beat = Beat { queue: queue.clone(), machine: machine.clone(), cards, job: Arc::new(Mutex::new(None)) };
        Worker {
            queue,
            machine,
            poll: Duration::from_secs(3),
            heartbeat: Duration::from_secs(fq::HEARTBEAT_SECS),
            stale_secs: fq::STALE_SECS,
            interrupt,
            renderer,
            beat,
        }
    }

    /// Looks at the queue once: resumes this machine's own unfinished job, else takes the oldest
    /// job of `todo/` a card is free for, else a stale job of another machine; renders it.
    pub fn step(&mut self) -> Step {
        let _ = fq::ensure_folders(&self.queue);
        let mut cards: Option<Vec<Card>> = None;
        let mine = self.queue.join(fq::RUNNING).join(&self.machine);
        for p in fq::json_files(&mine) {
            if let Some(s) = self.try_job(&p, Origin::Mine, &mut cards) {
                return s;
            }
        }
        for p in fq::json_files(&self.queue.join(fq::TODO)) {
            if let Some(s) = self.try_job(&p, Origin::Todo, &mut cards) {
                return s;
            }
        }
        let others: Vec<PathBuf> = std::fs::read_dir(self.queue.join(fq::RUNNING))
            .map(|rd| rd.flatten().map(|e| e.path()).filter(|p| p.is_dir() && *p != mine).collect())
            .unwrap_or_default();
        for dir in others {
            for p in fq::json_files(&dir) {
                if is_stale(&self.queue, &p, self.stale_secs) {
                    if let Some(s) = self.try_job(&p, Origin::Stale, &mut cards) {
                        return s;
                    }
                }
            }
        }
        Step::Idle
    }

    /// One job file: refused, cancelled, left waiting, or taken and rendered.
    fn try_job(&mut self, path: &Path, from: Origin, cards: &mut Option<Vec<Card>>) -> Option<Step> {
        let id = fq::id_of(path);
        let taken = |w: &Worker| if from == Origin::Mine { Some(path.to_path_buf()) } else { take(&w.queue, path, &w.machine) };
        // a job cancelled before it started, or one that cannot run here: moved out at once, by
        // the worker that wins it, with the reason
        let error = if fq::cancel_path(&self.queue, &id).exists() {
            None
        } else {
            match std::fs::read_to_string(path).map_err(|e| e.to_string()).and_then(|t| fq::parse_job(&t)) {
                Err(e) => Some(format!("not a job this worker reads: {e}")),
                Ok(job) => match check_job(&job) {
                    Err(e) => Some(e),
                    Ok(scene) => {
                        // no card with enough free memory: the job waits
                        let cards = cards.get_or_insert_with(|| (self.beat.cards)());
                        let card = choose_card(cards, job.device.index().ok().flatten(), min_free_of(&job), &[])?;
                        let at = taken(self)?;
                        return Some(self.render_job(&id, &at, &job, &scene, card));
                    }
                },
            }
        };
        let at = taken(self)?;
        let (dest, state) = (fq::FAILED, if error.is_some() { fq::STATE_FAILED } else { fq::CANCELLED });
        say(&format!("{id}: {}", error.as_deref().unwrap_or("cancelled before it started")));
        let st = Status {
            version: fq::VERSION,
            id: id.clone(),
            state: state.into(),
            machine: self.machine.clone(),
            updated: fq::now(),
            error,
            ..fq::status(&self.queue, &id).unwrap_or_default()
        };
        let _ = fq::write_json(&fq::status_path(&self.queue, &id), &st);
        let _ = std::fs::rename(&at, self.queue.join(dest).join(format!("{id}.json")));
        let _ = std::fs::remove_file(fq::cancel_path(&self.queue, &id));
        Some(Step::Processed { id, state: state.into() })
    }

    /// Renders a job taken into `running/<machine>/` (`at`) on `card`, following its frames in
    /// its status, and moves it where it ends.
    fn render_job(&mut self, id: &str, at: &Path, job: &Job, scene: &Path, card: usize) -> Step {
        // the files this job wrote before it was interrupted; a status left by an ended job of the
        // same id says nothing about this one
        let written = fq::status(&self.queue, id).filter(|s| matches!(s.state.as_str(), fq::QUEUED | fq::STATE_RUNNING)).map(|s| s.outputs).unwrap_or_default();
        let st = Status {
            version: fq::VERSION,
            id: id.into(),
            state: fq::STATE_RUNNING.into(),
            machine: self.machine.clone(),
            device: Some(card as u64),
            started: Some(fq::now()),
            updated: fq::now(),
            // a job resumed keeps the files it had written
            outputs: written.clone(),
            ..Default::default()
        };
        *self.beat.job.lock().unwrap_or_else(PoisonError::into_inner) = Some(st);
        self.beat.update(|_| {});
        self.beat.write_worker(&(self.beat.cards)());
        say(&format!("{id}: rendering {} on card {card}", job.scene));
        let stop_file = std::env::temp_dir().join(format!("adam-worker-{}-{id}.stop", std::process::id()));
        let _ = std::fs::remove_file(&stop_file);
        let cancel = fq::cancel_path(&self.queue, id);
        // (not writable: everything is rendered again, which is only slower)
        let list = std::env::temp_dir().join(format!("adam-worker-{}-{id}.written", std::process::id()));
        let resume = !written.is_empty() && std::fs::write(&list, written.join("\n")).is_ok();
        let args = job_args(job, scene, card, &[cancel.clone(), stop_file.clone()], resume.then_some(list.as_path()));
        // the options the command line would get, checked as it would check them
        let result = match crate::farm::parse_args(&args) {
            Err(e) => Err(format!("bad job: {e}")),
            Ok(_) => {
                let beat = self.beat.clone();
                let mut last_error = String::new();
                let mut on_line = |l: &str| follow_line(&beat, l, &mut last_error);
                let r = self.renderer.render(&args, &mut on_line, self.interrupt, &stop_file);
                r.map(|code| (code, last_error))
            }
        };
        let _ = std::fs::remove_file(&stop_file);
        let _ = std::fs::remove_file(&list);
        let (dest, state, error) = match result {
            Ok((crate::farm::EXIT_OK, _)) => (fq::DONE, fq::STATE_DONE, None),
            Ok((crate::farm::EXIT_STOPPED, _)) if cancel.exists() => (fq::FAILED, fq::CANCELLED, None),
            // a Ctrl+C: handed back for another worker, or this one when it starts again
            Ok((crate::farm::EXIT_STOPPED, _)) => (fq::TODO, fq::QUEUED, None),
            Ok((code, last)) => {
                (fq::FAILED, fq::STATE_FAILED, Some(if last.is_empty() { format!("gear-comp ended with exit code {code}") } else { last }))
            }
            Err(e) if self.interrupt.load(Ordering::SeqCst) >= 2 => {
                say(&format!("{id}: {e}; left in running/{} to be resumed", self.machine));
                *self.beat.job.lock().unwrap_or_else(PoisonError::into_inner) = None;
                return Step::Interrupted { id: id.into() };
            }
            Err(e) => (fq::FAILED, fq::STATE_FAILED, Some(e)),
        };
        self.beat.update(|s| {
            s.state = state.into();
            if state == fq::STATE_DONE && s.frames_total > 0 {
                s.frames_done = s.frames_total;
            }
            s.error = error.clone();
        });
        *self.beat.job.lock().unwrap_or_else(PoisonError::into_inner) = None;
        if let Err(e) = std::fs::rename(at, self.queue.join(dest).join(format!("{id}.json"))) {
            say(&format!("{id}: the job file could not be moved to {dest}/: {e}"));
        }
        // (a cancel that came during the last frame too, the job done: left there, it would cancel
        // the next job of that name before it starts; a job handed back keeps it)
        if state != fq::QUEUED {
            let _ = std::fs::remove_file(&cancel);
        }
        self.beat.write_worker(&(self.beat.cards)());
        say(&format!("{id}: {state}{}", error.map(|e| format!(": {e}")).unwrap_or_default()));
        Step::Processed { id: id.into(), state: state.into() }
    }

    /// Watches the queue until a Ctrl+C (or, with `once`, until one job was rendered).
    pub fn run(&mut self, once: bool) -> i32 {
        if let Err(e) = fq::ensure_folders(&self.queue) {
            eprintln!("Error: {}: {e}", self.queue.display());
            return crate::farm::EXIT_USAGE;
        }
        // the queue's own machine is trusted: the scenes and configs of its jobs sit beside it
        if let Some(h) = adam_engine::paths::network_host(&self.queue.to_string_lossy(), cfg!(windows)) {
            adam_engine::paths::set_prefs_hosts(&h);
        }
        let stop = Arc::new(AtomicBool::new(false));
        let (beat, every, done) = (self.beat.clone(), self.heartbeat, Arc::clone(&stop));
        let heart = std::thread::spawn(move || {
            let mut last = Instant::now() - every;
            while !done.load(Ordering::SeqCst) {
                if last.elapsed() >= every {
                    last = Instant::now();
                    beat.write_worker(&(beat.cards)());
                    beat.update(|_| {});
                }
                std::thread::sleep(Duration::from_millis(200));
            }
        });
        let cards = (self.beat.cards)();
        say(&format!("worker {} on {}", self.machine, self.queue.display()));
        for c in &cards {
            let mem = match (c.free_mb, c.total_mb) {
                (Some(f), Some(t)) => format!("{f} MB free of {t} MB"),
                _ => "memory unknown".into(),
            };
            say(&format!("  card {}: {} ({mem})", c.index, c.name));
        }
        if cards.is_empty() {
            say("  no graphics card: jobs wait in todo/");
        }
        loop {
            if self.interrupt.load(Ordering::SeqCst) > 0 {
                break;
            }
            match self.step() {
                Step::Processed { .. } if once => break,
                Step::Processed { .. } => {}
                Step::Interrupted { .. } => break,
                Step::Idle => {
                    let t = Instant::now();
                    while t.elapsed() < self.poll && self.interrupt.load(Ordering::SeqCst) == 0 {
                        std::thread::sleep(Duration::from_millis(100));
                    }
                }
            }
        }
        stop.store(true, Ordering::SeqCst);
        let _ = heart.join();
        self.beat.write_worker(&(self.beat.cards)());
        say("worker stopped");
        crate::farm::EXIT_OK
    }
}

/// A line of the child's `--json` output taken into the job's status: the frame begun, the
/// frames done, the files written; the last error kept for a failure.
fn follow_line(beat: &Beat, line: &str, last_error: &mut String) {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(line.trim()) else { return };
    let n = |k: &str| v[k].as_u64();
    match v["event"].as_str().unwrap_or("") {
        "frame" => beat.update(|s| {
            s.current_frame = v["frame"].as_i64();
            s.frames_total = n("total").unwrap_or(s.frames_total);
            s.frames_done = s.frames_done.max(n("index").unwrap_or(0));
        }),
        "frame_done" => beat.update(|s| {
            s.frames_total = n("total").unwrap_or(s.frames_total);
            s.frames_done = s.frames_done.max(n("done").unwrap_or(0));
        }),
        // (a clip counts once complete, by its "rendered" line, not by each frame encoded)
        "rendered" | "skipped" => {
            if let Some(p) = v["path"].as_str() {
                let mut g = beat.job.lock().unwrap_or_else(PoisonError::into_inner);
                if let Some(s) = g.as_mut().filter(|s| !s.outputs.iter().any(|o| o == p)) {
                    s.outputs.push(p.to_string());
                }
            }
        }
        "error" if v.get("retrying").is_none() => *last_error = v["message"].as_str().unwrap_or("").to_string(),
        "stalled" | "missing" => *last_error = line.to_string(),
        _ => {}
    }
}

// ----------------------------------------------------------- command line --

/// Ctrl+C presses in the worker (`run_worker`).
static INTERRUPTS: AtomicU8 = AtomicU8::new(0);

/// Ctrl+C counted instead of ending the process: the worker stops after the frame in progress.
#[cfg(windows)]
fn count_interrupts() {
    type Handler = unsafe extern "system" fn(u32) -> i32;
    extern "system" {
        fn SetConsoleCtrlHandler(handler: Option<Handler>, add: i32) -> i32;
    }
    unsafe extern "system" fn on_ctrl(kind: u32) -> i32 {
        // Ctrl+C and Ctrl+Break; closing the console, logoff and shutdown keep their default end
        if kind <= 1 {
            INTERRUPTS.fetch_add(1, Ordering::SeqCst);
            1
        } else {
            0
        }
    }
    unsafe {
        SetConsoleCtrlHandler(Some(on_ctrl), 1);
    }
}

#[cfg(unix)]
fn count_interrupts() {
    extern "C" {
        fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
    }
    extern "C" fn on_signal(_: i32) {
        INTERRUPTS.fetch_add(1, Ordering::SeqCst);
    }
    // SIGINT (Ctrl+C) and SIGTERM (a service manager stopping the worker)
    unsafe {
        signal(2, on_signal);
        signal(15, on_signal);
    }
}

/// This computer's name, as the queue's folders name it (`COMPUTERNAME` / `HOSTNAME`, read at
/// run time), made safe for a file name.
fn machine_name() -> Option<String> {
    let raw = std::env::var("COMPUTERNAME")
        .or_else(|_| std::env::var("HOSTNAME"))
        .ok()
        .or_else(|| std::fs::read_to_string("/etc/hostname").ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())?;
    Some(raw.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '-' }).collect())
}

/// Holds the machine's name in the queue for as long as the returned file lives. What is in
/// `running/<machine>/` belongs to the worker of that name: a second one under it would render the
/// first one's job at the same time. Err: another worker holds the name. A file system without
/// locks: no guard (None).
fn hold_name(queue: &Path, machine: &str) -> Result<Option<std::fs::File>, String> {
    let _ = fq::ensure_folders(queue);
    let path = queue.join(fq::WORKERS).join(format!("{machine}.lock"));
    let Ok(f) = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(&path) else { return Ok(None) };
    match f.try_lock() {
        Ok(()) => Ok(Some(f)),
        Err(std::fs::TryLockError::WouldBlock) => {
            Err(format!("a worker named {machine} already watches this queue: give this one a name of its own (--machine NAME), and its own cards (--gpus)"))
        }
        Err(std::fs::TryLockError::Error(_)) => Ok(None),
    }
}

/// `gear-comp --worker <queue> [--machine NAME] [--gpus 0,1] [--once]`; returns the exit code.
pub fn run_worker(args: &[String]) -> i32 {
    let usage = |e: &str| {
        eprintln!("{}\n", crate::farm::USAGE);
        eprintln!("Error: {e}");
        crate::farm::EXIT_USAGE
    };
    let (mut queue, mut machine, mut gpus, mut once) = (None, None, None, false);
    let mut i = 0;
    while i < args.len() {
        let (name, inline) = match args[i].split_once('=') {
            Some((n, v)) if n.starts_with("--") => (n, Some(v.to_string())),
            _ => (args[i].as_str(), None),
        };
        let mut value = || -> Option<String> {
            if inline.is_some() {
                return inline.clone();
            }
            i += 1;
            args.get(i).cloned()
        };
        match name {
            "--worker" => queue = value(),
            "--machine" => machine = value(),
            "--gpus" => {
                let v = value().unwrap_or_default();
                match v.split(',').map(|s| s.trim().parse::<usize>()).collect::<Result<Vec<_>, _>>() {
                    Ok(g) if !g.is_empty() => gpus = Some(g),
                    _ => return usage(&format!("--gpus {v}: card numbers from --list-gpus, separated by commas")),
                }
            }
            "--once" => once = true,
            other => return usage(&format!("{other}: not a worker option (--worker QUEUE [--machine NAME] [--gpus 0,1] [--once])")),
        }
        i += 1;
    }
    let Some(queue) = queue.filter(|q| !q.trim().is_empty()) else { return usage("--worker: the queue's folder is expected") };
    let Some(machine) = machine.or_else(machine_name) else { return usage("this computer's name is unknown: give it with --machine NAME") };
    // (Windows drops the dots a folder's name ends with: `render-01.` and `render-01` are one
    // `running/` folder, so one name)
    let machine = machine.trim_end_matches('.').to_string();
    if !fq::safe_name(&machine) {
        return usage(&format!("--machine {machine}: letters, digits, - _ and . only"));
    }
    let _name = match hold_name(Path::new(&queue), &machine) {
        Ok(f) => f,
        Err(e) => return usage(&e),
    };
    count_interrupts();
    let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("gear-comp"));
    let cards = Arc::new(local_cards(gpus));
    let mut w = Worker::new(PathBuf::from(queue), machine, cards, Box::new(ChildRender { exe }), &INTERRUPTS);
    w.run(once)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("adam_queue_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn no_interrupt() -> &'static AtomicU8 {
        Box::leak(Box::new(AtomicU8::new(0)))
    }

    /// One card with plenty of memory free.
    fn one_card() -> Arc<dyn Fn() -> Vec<Card> + Send + Sync> {
        Arc::new(|| vec![Card { index: 0, name: "card".into(), total_mb: Some(24000), free_mb: Some(20000), smi: Some(0) }])
    }

    /// Stands in for gear-comp: the frames' lines as it prints them, a stop file looked for
    /// before each frame (exit code 4), `after` called once each frame is done.
    struct FakeRender {
        frames: Vec<i32>,
        after: Box<dyn FnMut(usize) + Send>,
        seen_args: Arc<Mutex<Vec<String>>>,
    }

    impl Render for FakeRender {
        fn render(&mut self, args: &[String], line: &mut dyn FnMut(&str), _: &AtomicU8, _: &Path) -> Result<i32, String> {
            *self.seen_args.lock().unwrap() = args.to_vec();
            let stops: Vec<&String> = args.windows(2).filter(|w| w[0] == "--stop-file").map(|w| &w[1]).collect();
            let total = self.frames.len();
            for (k, f) in self.frames.iter().enumerate() {
                if stops.iter().any(|s| Path::new(s).exists()) {
                    line(r#"{"event":"stopped"}"#);
                    return Ok(crate::farm::EXIT_STOPPED);
                }
                line(&serde_json::json!({"event": "frame", "frame": f, "index": k, "total": total}).to_string());
                line(&serde_json::json!({"event": "rendered", "frame": f, "path": format!("out.{f:04}.exr")}).to_string());
                line(&serde_json::json!({"event": "frame_done", "frame": f, "done": k + 1, "total": total}).to_string());
                (self.after)(k);
            }
            Ok(0)
        }
    }

    fn fake(frames: Vec<i32>, after: impl FnMut(usize) + Send + 'static) -> (Box<dyn Render>, Arc<Mutex<Vec<String>>>) {
        let seen = Arc::new(Mutex::new(Vec::new()));
        (Box::new(FakeRender { frames, after: Box::new(after), seen_args: Arc::clone(&seen) }), seen)
    }

    /// A job for a scene file that exists (its content is never read here).
    fn job_for(q: &Path) -> Job {
        let scene = q.join("shot.adam");
        std::fs::write(&scene, "()").unwrap();
        Job { version: 1, app: fq::APP.into(), scene: scene.to_string_lossy().to_string(), frames: "1-3".into(), ..Default::default() }
    }

    fn state(q: &Path, id: &str) -> Status {
        fq::status(q, id).unwrap()
    }

    #[test]
    fn nvidia_smi_lines() {
        let csv = "0, NVIDIA GeForce RTX 4090, 24564, 3100, 00000000:01:00.0\n1, NVIDIA GeForce RTX 4090, 24564, 15800, 00000000:41:00.0\n2, Old Card, [N/A], [N/A]\n\n";
        let c = parse_smi_csv(csv);
        assert_eq!(c.len(), 2);
        assert_eq!(
            (c[1].index, c[1].name.as_str(), c[1].total_mb, c[1].free_mb, c[1].bus_id.as_str()),
            (1, "NVIDIA GeForce RTX 4090", 24564, 15800, "00000000:41:00.0")
        );
        // the query without the bus id, as the format document gives it
        let c = parse_smi_csv("0, NVIDIA RTX A6000, 49140, 47000\n");
        assert_eq!((c[0].free_mb, c[0].bus_id.as_str()), (47000, ""));
        assert_eq!(bus_key("00000000:41:00.0"), bus_key("0000:41:00.0"));
        assert_eq!(bus_key("0000:0a:00.1"), Some((10, 0, 1)));
        assert_eq!(bus_key(""), None);
    }

    /// wgpu's adapters matched with nvidia-smi's cards: one card per physical card (Vulkan and
    /// DX12 both list it), by bus id when it tells them apart, else by name in order.
    #[test]
    fn cards_matched_across_lists() {
        let ad = |name: &str, backend: &str, bus: &str| Adapter { name: name.into(), backend: backend.into(), bus_id: bus.into(), cpu: false };
        let smi =
            parse_smi_csv("0, NVIDIA GeForce RTX 4090, 24564, 3100, 00000000:01:00.0\n1, NVIDIA GeForce RTX 4090, 24564, 15800, 00000000:41:00.0\n");
        // Vulkan lists the second card first; DX12 gives both the first card's bus id
        let list = vec![
            ad("NVIDIA GeForce RTX 4090", "Vulkan", "0000:41:00.0"),
            ad("NVIDIA GeForce RTX 4090", "Vulkan", "0000:01:00.0"),
            ad("NVIDIA GeForce RTX 4090", "Dx12", "0000:01:00.0"),
            ad("NVIDIA GeForce RTX 4090", "Dx12", "0000:01:00.0"),
            Adapter { name: "llvmpipe".into(), backend: "Vulkan".into(), bus_id: String::new(), cpu: true },
        ];
        let c = match_cards(&list, &smi);
        assert_eq!(c.iter().map(|c| (c.index, c.free_mb)).collect::<Vec<_>>(), vec![(0, Some(15800)), (1, Some(3100))]);
        // DX12 alone: the same bus id twice, so by name in order
        let c = match_cards(&list[2..4], &smi);
        assert_eq!(c.iter().map(|c| (c.index, c.free_mb)).collect::<Vec<_>>(), vec![(0, Some(3100)), (1, Some(15800))]);
        // no nvidia-smi: the cards, memory unknown
        let c = match_cards(&list, &[]);
        assert_eq!(c.iter().map(|c| (c.index, c.free_mb)).collect::<Vec<_>>(), vec![(0, None), (1, None)]);
        let mut c = match_cards(&list, &smi);
        refresh(
            &mut c,
            &parse_smi_csv("0, NVIDIA GeForce RTX 4090, 24564, 9000, 00000000:01:00.0\n1, NVIDIA GeForce RTX 4090, 24564, 100, 00000000:41:00.0\n"),
        );
        assert_eq!(c.iter().map(|c| c.free_mb).collect::<Vec<_>>(), vec![Some(100), Some(9000)]);
    }

    #[test]
    fn first_card_with_enough_free_memory() {
        let card = |index, free| Card { index, name: "c".into(), total_mb: Some(24000), free_mb: free, smi: None };
        let cards = vec![card(0, Some(3100)), card(1, Some(15800)), card(2, None)];
        assert_eq!(choose_card(&cards, None, 9000, &[]), Some(1));
        assert_eq!(choose_card(&cards, None, 2000, &[]), Some(0));
        assert_eq!(choose_card(&cards, None, 9000, &[1]), Some(2), "memory unknown counts as free");
        assert_eq!(choose_card(&cards[..2], None, 16000, &[]), None, "the job waits");
        assert_eq!(choose_card(&cards, Some(0), 9000, &[]), None);
        assert_eq!(choose_card(&cards, Some(1), 9000, &[]), Some(1));
        assert_eq!(choose_card(&cards, Some(7), 0, &[]), None);
        let j = |min: Option<u64>, args: &[&str]| Job { min_free_mb: min, args: args.iter().map(|s| s.to_string()).collect(), ..Default::default() };
        assert_eq!(min_free_of(&j(None, &[])), crate::DEFAULT_POOL_MB);
        assert_eq!(min_free_of(&j(None, &["--pool", "64"])), 64);
        assert_eq!(min_free_of(&j(Some(9000), &["--pool", "64"])), 9000);
    }

    /// Two workers (two threads, two machines) after one job: exactly one gets it.
    #[test]
    fn one_worker_wins_a_job() {
        for round in 0..20 {
            let q = folder(&format!("race{round}"));
            let id = fq::submit(&q, job_for(&q)).unwrap();
            let file = q.join(fq::TODO).join(format!("{id}.json"));
            let barrier = Arc::new(std::sync::Barrier::new(2));
            let racers: Vec<_> = ["render-01", "render-02"]
                .into_iter()
                .map(|m| {
                    let (q, file, b) = (q.clone(), file.clone(), Arc::clone(&barrier));
                    std::thread::spawn(move || {
                        b.wait();
                        take(&q, &file, m).is_some()
                    })
                })
                .collect();
            let won: Vec<bool> = racers.into_iter().map(|t| t.join().unwrap()).collect();
            assert_eq!(won.iter().filter(|w| **w).count(), 1, "{won:?}");
            // and the job is in the winner's folder, not moved on by the loser
            let winner = if won[0] { "render-01" } else { "render-02" };
            assert!(mine_path(&q, winner, &id).is_file());
            assert!(!file.exists());
            let _ = std::fs::remove_dir_all(&q);
        }
    }

    /// A job file that would make the render machine run code, one of another app, one of a
    /// later version and one without its scene: each moved to failed/ with the reason.
    #[test]
    fn refused_jobs_fail_with_their_reason() {
        let q = folder("refuse");
        let (r, seen) = fake(vec![1], |_| {});
        let mut w = Worker::new(q.clone(), "render-01".into(), one_card(), r, no_interrupt());
        let script = fq::submit(&q, Job { args: vec!["--script".into(), "//server/share/evil.py".into()], ..job_for(&q) }).unwrap();
        assert_eq!(w.step(), Step::Processed { id: script.clone(), state: "failed".into() });
        let st = state(&q, &script);
        assert!(st.error.as_deref().unwrap().contains("--script"), "{st:?}");
        assert!(q.join(fq::FAILED).join(format!("{script}.json")).is_file());
        let other = fq::submit(&q, Job { app: "gear-render".into(), ..job_for(&q) }).unwrap();
        assert_eq!(w.step(), Step::Processed { id: other.clone(), state: "failed".into() });
        assert!(state(&q, &other).error.unwrap().contains("gear-render"));
        let missing = fq::submit(&q, Job { scene: q.join("gone.adam").to_string_lossy().to_string(), ..job_for(&q) }).unwrap();
        assert_eq!(w.step(), Step::Processed { id: missing.clone(), state: "failed".into() });
        assert!(state(&q, &missing).error.unwrap().contains("scene not found"));
        std::fs::write(q.join(fq::TODO).join("later.json"), r#"{"version": 2, "app": "gear-comp"}"#).unwrap();
        assert_eq!(w.step(), Step::Processed { id: "later".into(), state: "failed".into() });
        assert!(state(&q, "later").error.unwrap().contains("version 2"));
        assert!(seen.lock().unwrap().is_empty(), "nothing rendered");
        assert_eq!(w.step(), Step::Idle);
        let _ = std::fs::remove_dir_all(&q);
    }

    /// A job taken and rendered: the command line it gets, its status after each frame, done/.
    #[test]
    fn a_job_is_rendered_and_done() {
        let q = folder("done");
        let (r, seen) = fake(vec![1, 2, 3], |_| {});
        let mut w = Worker::new(q.clone(), "render-01".into(), one_card(), r, no_interrupt());
        let id = fq::submit(&q, Job { outputs: vec!["Out".into()], args: vec!["--pool".into(), "64".into()], ..job_for(&q) }).unwrap();
        assert_eq!(w.step(), Step::Processed { id: id.clone(), state: "done".into() });
        let st = state(&q, &id);
        assert_eq!((st.frames_done, st.frames_total, st.current_frame, st.device, st.machine.as_str()), (3, 3, Some(3), Some(0), "render-01"));
        assert_eq!(st.outputs, vec!["out.0001.exr", "out.0002.exr", "out.0003.exr"]);
        assert!(q.join(fq::DONE).join(format!("{id}.json")).is_file());
        let args = seen.lock().unwrap().clone();
        let o = crate::farm::parse_args(&args).unwrap();
        assert_eq!(
            (o.writes.as_slice(), o.frames.as_deref(), o.gpu.as_deref(), o.skip_existing, o.json, o.pool_mb),
            (&["Out".to_string()][..], Some("1-3"), Some("0"), false, true, Some(64))
        );
        assert_eq!(o.stop_files.len(), 2);
        let wf: fq::WorkerFile = fq::read_json(&q.join(fq::WORKERS).join("render-01.json")).unwrap();
        assert_eq!((wf.devices.len(), wf.job), (1, None));
        // without a card with enough memory, the next job waits in todo/
        let mut w = Worker::new(q.clone(), "render-01".into(), one_card(), fake(vec![1], |_| {}).0, no_interrupt());
        let big = fq::submit(&q, Job { min_free_mb: Some(30000), ..job_for(&q) }).unwrap();
        assert_eq!(w.step(), Step::Idle);
        assert!(q.join(fq::TODO).join(format!("{big}.json")).is_file());
        let _ = std::fs::remove_dir_all(&q);
    }

    /// A job taken a moment ago has the status of before (`queued` an hour ago, or the silent
    /// machine's it was taken over from) until its worker writes the first of its own: it is not
    /// another worker's to take.
    #[test]
    fn a_job_just_taken_is_not_stale() {
        let q = folder("taken");
        fq::ensure_folders(&q).unwrap();
        let long_ago = std::time::SystemTime::now() - Duration::from_secs(3600);
        let set_time = |p: &Path| std::fs::File::options().write(true).open(p).unwrap().set_modified(long_ago).unwrap();
        let status = |state: &str, machine: &str, ago: i64| {
            let st = Status { version: 1, id: "a".into(), state: state.into(), machine: machine.into(), updated: fq::utc_text(fq::now_secs() - ago), ..Default::default() };
            fq::write_json(&fq::status_path(&q, "a"), &st).unwrap();
        };
        let job = q.join(fq::TODO).join("a.json");
        std::fs::write(&job, "{}").unwrap();
        set_time(&job);
        status("queued", "", 3600);
        let at = take(&q, &job, "render-02").unwrap();
        assert!(!is_stale(&q, &at, fq::STALE_SECS), "taken a moment ago");
        // its worker gone without a word since: stale by the file's time, then by its status
        set_time(&at);
        assert!(is_stale(&q, &at, fq::STALE_SECS));
        status("running", "render-02", 10);
        assert!(!is_stale(&q, &at, fq::STALE_SECS));
        status("running", "RENDER-02.", 10);
        assert!(!is_stale(&q, &at, fq::STALE_SECS), "the same folder on Windows");
        status("running", "render-02", fq::STALE_SECS + 60);
        assert!(is_stale(&q, &at, fq::STALE_SECS));
        // taken over by a third: the status still the silent worker's, the take a moment ago
        let at = take(&q, &at, "render-03").unwrap();
        assert!(!is_stale(&q, &at, fq::STALE_SECS), "taken over a moment ago");
        let _ = std::fs::remove_dir_all(&q);
    }

    /// A cancel dropped during a job's last frame: the job is done, and the next one of that name
    /// renders (it was cancelled before it started).
    #[test]
    fn a_late_cancel_spares_the_next_job() {
        let q = folder("late");
        let id = fq::submit(&q, Job { id: "shot".into(), ..job_for(&q) }).unwrap();
        let q2 = q.clone();
        let (r, _) = fake(vec![1], move |_| fq::cancel(&q2, "shot").unwrap());
        let mut w = Worker::new(q.clone(), "render-01".into(), one_card(), r, no_interrupt());
        assert_eq!(w.step(), Step::Processed { id: id.clone(), state: "done".into() });
        assert!(!fq::cancel_path(&q, &id).exists());
        fq::submit(&q, Job { id: "shot".into(), ..job_for(&q) }).unwrap();
        let mut w = Worker::new(q.clone(), "render-01".into(), one_card(), fake(vec![1], |_| {}).0, no_interrupt());
        assert_eq!(w.step(), Step::Processed { id, state: "done".into() });
        let _ = std::fs::remove_dir_all(&q);
    }

    /// An OCIO config on a machine that is not trusted is refused, also behind a flag whose value
    /// looks like `--ocio`; what passes reaches gear-comp with each value tied to its flag.
    #[test]
    fn a_value_is_never_another_flag() {
        let q = folder("flags");
        let job = |args: &[&str]| Job { outputs: vec!["--worker".into()], args: args.iter().map(|a| a.to_string()).collect(), ..job_for(&q) };
        #[cfg(windows)]
        for args in [&["--ocio", "//elsewhere/x/c.ocio"][..], &["--views", "--ocio", "--ocio", "//elsewhere/x/c.ocio"], &["--ocio=//?/UNC/elsewhere/x/c.ocio"]] {
            assert!(check_job(&job(args)).unwrap_err().contains("elsewhere"), "{args:?}");
        }
        let j = job(&["--views", "--script", "--pool", "64"]);
        assert!(check_job(&j).is_ok());
        let args = job_args(&j, Path::new("s.adam"), 0, &[], None);
        assert!(!args.iter().any(|a| a == "--script" || a == "--worker"), "{args:?}");
        let o = crate::farm::parse_args(&args).unwrap();
        assert_eq!((o.writes, o.views, o.pool_mb), (vec!["--worker".to_string()], Some(vec!["--script".to_string()]), Some(64)));
        let _ = std::fs::remove_dir_all(&q);
    }

    /// One worker per name: a second one would take the first one's running job for its own.
    #[test]
    fn a_name_is_held_by_one_worker() {
        let q = folder("name");
        let first = hold_name(&q, "render-01").unwrap();
        assert!(first.is_some());
        assert!(hold_name(&q, "render-01").unwrap_err().contains("--machine"));
        assert!(hold_name(&q, "render-01-b").unwrap().is_some());
        drop(first);
        assert!(hold_name(&q, "render-01").unwrap().is_some());
        let _ = std::fs::remove_dir_all(&q);
    }

    /// A job sent again under the id of one that ended starts from nothing.
    #[test]
    fn an_ended_jobs_files_are_not_a_resume() {
        let q = folder("again");
        let id = fq::submit(&q, job_for(&q)).unwrap();
        let st = Status { version: 1, id: id.clone(), state: "done".into(), updated: fq::now(), outputs: vec!["old.exr".into()], ..Default::default() };
        fq::write_json(&fq::status_path(&q, &id), &st).unwrap();
        let (r, seen) = fake(vec![1], |_| {});
        let mut w = Worker::new(q.clone(), "render-01".into(), one_card(), r, no_interrupt());
        assert_eq!(w.step(), Step::Processed { id: id.clone(), state: "done".into() });
        assert!(!seen.lock().unwrap().iter().any(|a| a == "--written-list"));
        assert_eq!(state(&q, &id).outputs, vec!["out.0001.exr"]);
        let _ = std::fs::remove_dir_all(&q);
    }

    /// A cancel file dropped while the job renders stops it before its next frame: cancelled,
    /// the job in failed/, the frames before kept.
    #[test]
    fn a_cancel_stops_between_frames() {
        let q = folder("cancel");
        let id = fq::submit(&q, job_for(&q)).unwrap();
        let (q2, id2) = (q.clone(), id.clone());
        let (r, _) = fake(vec![1, 2, 3], move |k| {
            if k == 0 {
                fq::cancel(&q2, &id2).unwrap();
            }
        });
        let mut w = Worker::new(q.clone(), "render-01".into(), one_card(), r, no_interrupt());
        assert_eq!(w.step(), Step::Processed { id: id.clone(), state: "cancelled".into() });
        let st = state(&q, &id);
        assert_eq!((st.frames_done, st.frames_total), (1, 3));
        assert!(q.join(fq::FAILED).join(format!("{id}.json")).is_file());
        assert!(!fq::cancel_path(&q, &id).exists());
        // cancelled while waiting: never rendered
        let id = fq::submit(&q, job_for(&q)).unwrap();
        fq::cancel(&q, &id).unwrap();
        let (r, seen) = fake(vec![1], |_| {});
        let mut w = Worker::new(q.clone(), "render-01".into(), one_card(), r, no_interrupt());
        assert_eq!(w.step(), Step::Processed { id: id.clone(), state: "cancelled".into() });
        assert!(seen.lock().unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&q);
    }

    /// A job running on another machine whose status was last written 6 minutes ago is taken
    /// over and resumed; one written a minute ago is left to its worker.
    #[test]
    fn stale_jobs_are_taken_over() {
        let q = folder("stale");
        let running = |age: i64| {
            let id = fq::submit(&q, job_for(&q)).unwrap();
            let other = q.join(fq::RUNNING).join("render-02");
            std::fs::create_dir_all(&other).unwrap();
            std::fs::rename(q.join(fq::TODO).join(format!("{id}.json")), other.join(format!("{id}.json"))).unwrap();
            let st = Status {
                version: 1,
                id: id.clone(),
                state: "running".into(),
                machine: "render-02".into(),
                updated: fq::utc_text(fq::now_secs() - age),
                outputs: vec!["out.0001.exr".into()],
                ..Default::default()
            };
            fq::write_json(&fq::status_path(&q, &id), &st).unwrap();
            id
        };
        let fresh = running(60);
        let stale = running(6 * 60);
        let (r, seen) = fake(vec![1, 2, 3], |_| {});
        let mut w = Worker::new(q.clone(), "render-01".into(), one_card(), r, no_interrupt());
        assert_eq!(w.step(), Step::Processed { id: stale.clone(), state: "done".into() });
        // resumed: only what the first worker wrote is left, not whatever is on disk
        let args = seen.lock().unwrap().clone();
        assert!(args.iter().any(|a| a == "--written-list") && !args.iter().any(|a| a == "--skip-existing"), "{args:?}");
        let st = state(&q, &stale);
        assert_eq!(st.machine, "render-01");
        assert_eq!(st.outputs[0], "out.0001.exr", "the files of the first worker kept");
        assert_eq!(w.step(), Step::Idle);
        assert!(q.join(fq::RUNNING).join("render-02").join(format!("{fresh}.json")).is_file());
        let _ = std::fs::remove_dir_all(&q);
    }
}
