//! The graphics card as the whole machine uses it: its memory in use, and the other programs
//! that hold its memory or keep it busy. Another program that fills the card or keeps it busy
//! for a long time (a renderer, a game, a benchmark) can make the graphics driver take the card
//! away from Gear Comp; with this, the window warns before it happens (status line, the GPU
//! readout of the viewer), the message after a lost card names the likely cause instead of the
//! driver's error alone, and the tile pool is made smaller at launch when other programs already
//! hold much of the card.
//!
//! Windows: the performance counters Task Manager shows (GPU Adapter Memory, GPU Process Memory,
//! GPU Engine), on the adapter Gear Comp uses. Per program, "Local Usage" (what it has in the
//! card's memory): "Dedicated Usage" also counts what a program shares with others, dwm.exe then
//! showing more than the card holds. Linux: nvidia-smi (memory per program, no load
//! per program), or the card's total and used memory in sysfs (AMD, Intel). macOS (memory shared
//! with the system): nothing.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// A program using the graphics card, other than this Gear Comp.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Other {
    /// Executable name (`bench.exe`), or `pid 1234` when it cannot be read.
    pub name: String,
    /// Dedicated memory it holds on the card (bytes).
    pub mem: u64,
    /// Load of its busiest kind of engine (3D, compute, copy…), in percent; None: unknown.
    pub busy: Option<f32>,
    /// Busy (at least `BUSY_PCT`) in each of the last `BUSY_SAMPLES` samples.
    pub heavy: bool,
}

/// The card at one moment.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Snapshot {
    /// The card's memory (bytes).
    pub total: u64,
    /// In use by every program (bytes).
    pub used: u64,
    /// Of it, this Gear Comp (bytes).
    pub ours: u64,
    /// The heaviest other programs first (at most `KEEP_OTHERS`).
    pub others: Vec<Other>,
}

/// A program at this load or more is busy with the card.
pub const BUSY_PCT: f32 = 60.0;
/// Samples in a row a busy program needs to count as heavy (about 10 s on Windows).
const BUSY_SAMPLES: u32 = 3;
const KEEP_OTHERS: usize = 4;
/// The card is almost full from this share of its memory in use.
pub const FULL_SHARE: f64 = 0.93;
/// …and no longer once it went back under this one (a new warning can then come).
pub const CLEAR_SHARE: f64 = 0.85;

/// What most likely made the card go away, from the moment just before.
#[derive(Clone, Debug, PartialEq)]
pub enum Cause {
    /// The card's memory was almost full.
    MemoryFull,
    /// Another program kept the card busy.
    OtherBusy,
    Unknown,
}

impl Snapshot {
    pub fn share_used(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            self.used as f64 / self.total as f64
        }
    }

    pub fn cause(&self) -> Cause {
        if self.share_used() >= FULL_SHARE {
            Cause::MemoryFull
        } else if self.others.iter().any(|o| o.busy.is_some_and(|b| b >= BUSY_PCT)) {
            Cause::OtherBusy
        } else {
            Cause::Unknown
        }
    }

    /// "bench.exe (8.2 GB, 99 %), chrome.exe (1.1 GB)": the programs that matter for `cause`
    /// (holding at least 256 MB, or busy).
    pub fn others_text(&self) -> String {
        let mut v = Vec::new();
        for o in &self.others {
            let busy = o.busy.filter(|b| *b >= 10.0);
            if o.mem < 256 << 20 && busy.is_none() {
                continue;
            }
            let mut parts = Vec::new();
            if o.mem >= 256 << 20 {
                parts.push(format!("{} GB", gb(o.mem)));
            }
            if let Some(b) = busy {
                parts.push(format!("{b:.0} %"));
            }
            v.push(format!("{} ({})", o.name, parts.join(", ")));
        }
        v.join(", ")
    }

    /// "bench.exe (92 %, 4.1 GB)": the busy programs only.
    pub fn busy_text(&self) -> String {
        let busy = self.others.iter().filter(|o| o.busy.is_some_and(|b| b >= BUSY_PCT));
        busy.map(|o| format!("{} ({:.0} %, {} GB)", o.name, o.busy.unwrap_or(0.0), gb(o.mem))).collect::<Vec<_>>().join(", ")
    }

    /// The programs to close or pause for `cause`: the busy ones, or those holding the most
    /// memory (at most two, 256 MB or more).
    pub fn culprits(&self) -> Vec<String> {
        match self.cause() {
            Cause::OtherBusy => self.others.iter().filter(|o| o.busy.is_some_and(|b| b >= BUSY_PCT)).map(|o| o.name.clone()).collect(),
            Cause::MemoryFull => {
                let mut v: Vec<&Other> = self.others.iter().filter(|o| o.mem >= 256 << 20).collect();
                v.sort_by(|a, b| b.mem.cmp(&a.mem));
                v.into_iter().take(2).map(|o| o.name.clone()).collect()
            }
            Cause::Unknown => Vec::new(),
        }
    }

    /// One line for the session log.
    pub fn log_line(&self) -> String {
        format!("card {} / {} GB in use (Gear Comp {} GB); other programs: {}", gb(self.used), gb(self.total), gb(self.ours), {
            let o = self.others_text();
            if o.is_empty() {
                "none of note".to_string()
            } else {
                o
            }
        })
    }
}

/// Bytes as GB with one decimal.
pub fn gb(b: u64) -> String {
    format!("{:.1}", b as f64 / (1u64 << 30) as f64)
}

/// The latest snapshot, updated by a thread (every 3 s on Windows, 5 s on Linux) that ends with
/// the watcher.
pub struct Watcher {
    latest: Arc<Mutex<Option<(Instant, Snapshot)>>>,
    stop: Arc<AtomicBool>,
}

impl Watcher {
    /// The thread measures on its own (the counters stay on the thread that opened them);
    /// `latest` stays None where nothing can be measured.
    pub fn start(adapter_name: &str) -> Watcher {
        let latest = Arc::new(Mutex::new(None));
        let stop = Arc::new(AtomicBool::new(false));
        let (l, s) = (latest.clone(), stop.clone());
        let name = adapter_name.to_string();
        let _ = std::thread::Builder::new().name("gpu-use".into()).spawn(move || {
            adam_core::platform::lower_thread_priority();
            let Some(mut probe) = sys::Probe::open(&name) else { return };
            let mut runs: std::collections::HashMap<String, u32> = Default::default();
            while !s.load(Ordering::Relaxed) {
                if let Some(mut snap) = probe.sample() {
                    mark_heavy(&mut snap, &mut runs);
                    if let Ok(mut g) = l.lock() {
                        *g = Some((Instant::now(), snap));
                    }
                }
                let until = Instant::now() + sys::PERIOD;
                while Instant::now() < until && !s.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(200));
                }
            }
        });
        Watcher { latest, stop }
    }

    /// The latest snapshot, if it is at most `max_age` old.
    pub fn latest(&self, max_age: Duration) -> Option<Snapshot> {
        let g = self.latest.lock().ok()?;
        g.as_ref().filter(|(at, _)| at.elapsed() <= max_age).map(|(_, s)| s.clone())
    }
}

impl Drop for Watcher {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// One snapshot now, on this thread (at launch, before the tile pool is made). Memory only.
pub fn snapshot_now(adapter_name: &str) -> Option<Snapshot> {
    sys::Probe::open(adapter_name)?.sample()
}

/// `heavy`: busy in each of the last samples (counted per program name).
fn mark_heavy(s: &mut Snapshot, runs: &mut std::collections::HashMap<String, u32>) {
    let busy: std::collections::HashSet<String> = s.others.iter().filter(|o| o.busy.is_some_and(|b| b >= BUSY_PCT)).map(|o| o.name.clone()).collect();
    runs.retain(|k, _| busy.contains(k));
    for k in &busy {
        *runs.entry(k.clone()).or_default() += 1;
    }
    for o in &mut s.others {
        o.heavy = runs.get(&o.name).is_some_and(|n| *n >= BUSY_SAMPLES);
    }
}

/// The tile pool for this session: `want`, made smaller when the other programs already hold so
/// much of the card that the pool would not fit beside them with a margin (the display, egui,
/// Glow and flare buffers, a little room for the other programs). Returns the pool and, when it
/// was made smaller, the bytes the others hold.
pub fn fit_pool(want: u64, s: &Snapshot) -> (u64, Option<u64>) {
    if s.total == 0 {
        return (want, None);
    }
    let others = s.used.saturating_sub(s.ours);
    let margin = (s.total / 8).max(2 << 30);
    let room = s.total.saturating_sub(others).saturating_sub(margin);
    let floor = 1500u64 << 20;
    if room >= want {
        return (want, None);
    }
    // round down to 500 MB, as the settings do
    let fit = (room / (500 << 20) * (500 << 20)).max(floor).min(want);
    if fit + (500 << 20) > want {
        (want, None)
    } else {
        (fit, Some(others))
    }
}

/// Windows performance counter instance: `pid_1234_luid_0x00000000_0x0000d1a5_phys_0[_eng_3_engtype_3D]`
/// or `luid_…_phys_0` → (pid, luid "luid_0x…_0x…", engine type).
#[cfg_attr(not(windows), allow(dead_code))]
fn parse_instance(name: &str) -> Option<(Option<u32>, String, Option<String>)> {
    let n = name.to_ascii_lowercase();
    let (pid, rest) = match n.strip_prefix("pid_") {
        Some(r) => {
            let (p, rest) = r.split_once('_')?;
            (Some(p.parse().ok()?), rest.to_string())
        }
        None => (None, n.clone()),
    };
    let rest = rest.strip_prefix("luid_")?;
    let mut it = rest.splitn(3, '_');
    let (hi, lo) = (it.next()?, it.next()?);
    let luid = format!("luid_{hi}_{lo}");
    let eng = rest.split_once("engtype_").map(|(_, e)| e.to_string());
    Some((pid, luid, eng))
}

#[cfg(windows)]
mod sys {
    use super::{parse_instance, Other, Snapshot, KEEP_OTHERS};
    use std::collections::HashMap;
    use std::time::Duration;
    use windows::core::{PCWSTR, PWSTR};
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE};
    use windows::Win32::System::Performance::*;
    use windows::Win32::System::Threading::{OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION};

    pub const PERIOD: Duration = Duration::from_secs(3);
    const PDH_FMT_NOCAP100: u32 = 0x8000;

    pub struct Probe {
        q: PDH_HQUERY,
        adapter: PDH_HCOUNTER,
        process: PDH_HCOUNTER,
        engine: Option<PDH_HCOUNTER>,
        luid: String,
        total: u64,
        names: HashMap<u32, String>,
        /// A load counter has a value from its second collection on.
        primed: bool,
    }

    /// The adapter Gear Comp draws with (by the name wgpu gives; else the one with the most
    /// memory): its counter name ("luid_0x…_0x…") and memory.
    fn adapter(name: &str) -> Option<(String, u64)> {
        unsafe {
            let f: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
            let (mut named, mut best): (Option<(String, u64)>, Option<(String, u64)>) = (None, None);
            let mut i = 0;
            while let Ok(a) = f.EnumAdapters1(i) {
                i += 1;
                let Ok(d) = a.GetDesc1() else { continue };
                if d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
                    continue;
                }
                let desc = String::from_utf16_lossy(&d.Description).trim_end_matches('\0').trim().to_string();
                let luid = format!("luid_0x{:08x}_0x{:08x}", d.AdapterLuid.HighPart as u32, d.AdapterLuid.LowPart);
                let mem = d.DedicatedVideoMemory as u64;
                if named.is_none() && !name.is_empty() && desc.eq_ignore_ascii_case(name.trim()) {
                    named = Some((luid.clone(), mem));
                }
                if best.as_ref().is_none_or(|b| mem > b.1) {
                    best = Some((luid, mem));
                }
            }
            named.or(best).filter(|(_, m)| *m > 0)
        }
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }

    impl Probe {
        pub fn open(adapter_name: &str) -> Option<Probe> {
            let (luid, total) = adapter(adapter_name)?;
            unsafe {
                let mut q = PDH_HQUERY::default();
                if PdhOpenQueryW(PCWSTR::null(), 0, &mut q) != 0 {
                    return None;
                }
                let add = |path: &str| {
                    let w = wide(path);
                    let mut c = PDH_HCOUNTER::default();
                    (PdhAddEnglishCounterW(q, PCWSTR(w.as_ptr()), 0, &mut c) == 0).then_some(c)
                };
                let (Some(adapter), Some(process)) = (add(r"\GPU Adapter Memory(*)\Dedicated Usage"), add(r"\GPU Process Memory(*)\Local Usage")) else {
                    PdhCloseQuery(q);
                    return None;
                };
                let engine = add(r"\GPU Engine(*)\Utilization Percentage");
                Some(Probe { q, adapter, process, engine, luid, total, names: HashMap::new(), primed: false })
            }
        }

        fn values(&self, c: PDH_HCOUNTER, fmt: u32) -> Vec<(String, f64)> {
            unsafe {
                let (mut size, mut count) = (0u32, 0u32);
                let r = PdhGetFormattedCounterArrayW(c, PDH_FMT(fmt), &mut size, &mut count, None);
                if r != PDH_MORE_DATA || size == 0 {
                    return Vec::new();
                }
                // the items, then the strings they point to, in one buffer
                let n = (size as usize).div_ceil(std::mem::size_of::<PDH_FMT_COUNTERVALUE_ITEM_W>()) + 1;
                let mut buf: Vec<PDH_FMT_COUNTERVALUE_ITEM_W> = vec![Default::default(); n];
                if PdhGetFormattedCounterArrayW(c, PDH_FMT(fmt), &mut size, &mut count, Some(buf.as_mut_ptr())) != 0 {
                    return Vec::new();
                }
                buf.iter()
                    .take(count as usize)
                    .filter(|it| it.FmtValue.CStatus == 0 || it.FmtValue.CStatus == 1)
                    .filter_map(|it| {
                        let name = it.szName.to_string().ok()?;
                        let v = if fmt & PDH_FMT_LARGE.0 != 0 { it.FmtValue.Anonymous.largeValue as f64 } else { it.FmtValue.Anonymous.doubleValue };
                        Some((name, v))
                    })
                    .collect()
            }
        }

        fn name_of(&mut self, pid: u32) -> String {
            if let Some(n) = self.names.get(&pid) {
                return n.clone();
            }
            let n = unsafe {
                OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid).ok().and_then(|h| {
                    let mut buf = [0u16; 1024];
                    let mut len = buf.len() as u32;
                    let r = QueryFullProcessImageNameW(h, PROCESS_NAME_WIN32, PWSTR(buf.as_mut_ptr()), &mut len);
                    let _ = CloseHandle(h);
                    r.ok()?;
                    let full = String::from_utf16_lossy(&buf[..len as usize]);
                    std::path::Path::new(&full).file_name().map(|f| f.to_string_lossy().into_owned())
                })
            }
            .unwrap_or_else(|| format!("pid {pid}"));
            if self.names.len() > 512 {
                self.names.clear();
            }
            self.names.insert(pid, n.clone());
            n
        }

        pub fn sample(&mut self) -> Option<Snapshot> {
            unsafe {
                if PdhCollectQueryData(self.q) != 0 {
                    return None;
                }
            }
            let me = std::process::id();
            let ours_luid = |n: &str| parse_instance(n).filter(|(_, l, _)| *l == self.luid);
            let used = self.values(self.adapter, PDH_FMT_LARGE.0).iter().filter(|(n, _)| ours_luid(n).is_some()).map(|(_, v)| *v as u64).sum();
            let mut mem: HashMap<u32, u64> = HashMap::new();
            for (n, v) in self.values(self.process, PDH_FMT_LARGE.0) {
                if let Some((Some(pid), _, _)) = ours_luid(&n) {
                    *mem.entry(pid).or_default() += v as u64;
                }
            }
            // load: per program and kind of engine, the sum of its engines; the busiest kind
            let mut busy: HashMap<u32, f32> = HashMap::new();
            if let (Some(e), true) = (self.engine, self.primed) {
                let mut per: HashMap<(u32, String), f64> = HashMap::new();
                for (n, v) in self.values(e, PDH_FMT_DOUBLE.0 | PDH_FMT_NOCAP100) {
                    if let Some((Some(pid), _, Some(kind))) = ours_luid(&n) {
                        *per.entry((pid, kind)).or_default() += v;
                    }
                }
                for ((pid, _), v) in per {
                    let b = busy.entry(pid).or_default();
                    *b = b.max(v.min(100.0) as f32);
                }
            }
            let known_busy = self.engine.is_some() && self.primed;
            self.primed = true;
            let ours = mem.get(&me).copied().unwrap_or(0);
            let mut pids: Vec<u32> = mem.keys().chain(busy.keys()).copied().filter(|p| *p != me && *p != 0).collect();
            pids.sort_unstable();
            pids.dedup();
            let mut others: Vec<Other> = pids
                .into_iter()
                .map(|pid| Other {
                    name: self.name_of(pid),
                    mem: mem.get(&pid).copied().unwrap_or(0),
                    busy: known_busy.then(|| busy.get(&pid).copied().unwrap_or(0.0)),
                    heavy: false,
                })
                .collect();
            super::sort_others(&mut others);
            others.truncate(KEEP_OTHERS);
            Some(Snapshot { total: self.total, used, ours, others })
        }
    }

    impl Drop for Probe {
        fn drop(&mut self) {
            unsafe {
                PdhCloseQuery(self.q);
            }
        }
    }
}

#[cfg(target_os = "linux")]
mod sys {
    use super::{Other, Snapshot, KEEP_OTHERS};
    use std::time::Duration;

    pub const PERIOD: Duration = Duration::from_secs(5);

    pub struct Probe {
        nvidia: bool,
    }

    fn smi(args: &[&str]) -> Option<String> {
        let out = std::process::Command::new("nvidia-smi").args(args).output().ok()?;
        out.status.success().then(|| String::from_utf8_lossy(&out.stdout).into_owned())
    }

    fn sysfs() -> Option<(u64, u64)> {
        let mut best: Option<(u64, u64)> = None;
        for d in std::fs::read_dir("/sys/class/drm").ok()?.flatten() {
            let read = |f: &str| std::fs::read_to_string(d.path().join(f)).ok().and_then(|s| s.trim().parse::<u64>().ok());
            if let (Some(t), Some(u)) = (read("device/mem_info_vram_total"), read("device/mem_info_vram_used")) {
                if best.is_none_or(|b| t > b.0) {
                    best = Some((t, u));
                }
            }
        }
        best
    }

    impl Probe {
        pub fn open(_adapter_name: &str) -> Option<Probe> {
            if smi(&["--query-gpu=memory.total", "--format=csv,noheader,nounits"]).is_some() {
                return Some(Probe { nvidia: true });
            }
            sysfs().map(|_| Probe { nvidia: false })
        }

        pub fn sample(&mut self) -> Option<Snapshot> {
            if !self.nvidia {
                let (total, used) = sysfs()?;
                return Some(Snapshot { total, used, ours: 0, others: Vec::new() });
            }
            // the card with the most memory (MiB)
            let g = smi(&["--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"])?;
            let (total, used) = g
                .lines()
                .filter_map(|l| {
                    let mut it = l.split(',').map(|s| s.trim().parse::<u64>().ok());
                    Some((it.next()??, it.next()??))
                })
                .max_by_key(|(t, _)| *t)?;
            let me = std::process::id();
            let (mut ours, mut others) = (0u64, Vec::new());
            for l in smi(&["--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"]).unwrap_or_default().lines() {
                let f: Vec<&str> = l.split(',').map(str::trim).collect();
                let (Some(pid), Some(m)) = (f.first().and_then(|p| p.parse::<u32>().ok()), f.get(2).and_then(|m| m.parse::<u64>().ok())) else { continue };
                if pid == me {
                    ours += m << 20;
                    continue;
                }
                let name = f.get(1).and_then(|n| std::path::Path::new(n).file_name()).map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| format!("pid {pid}"));
                others.push(Other { name, mem: m << 20, busy: None, heavy: false });
            }
            super::sort_others(&mut others);
            others.truncate(KEEP_OTHERS);
            Some(Snapshot { total: total << 20, used: used << 20, ours, others })
        }
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
mod sys {
    use super::Snapshot;
    use std::time::Duration;

    pub const PERIOD: Duration = Duration::from_secs(5);

    pub struct Probe;

    impl Probe {
        pub fn open(_adapter_name: &str) -> Option<Probe> {
            None
        }

        pub fn sample(&mut self) -> Option<Snapshot> {
            None
        }
    }
}

/// Heaviest first: busy programs, then by memory.
fn sort_others(v: &mut [Other]) {
    v.sort_by(|a, b| {
        let ka = (a.busy.unwrap_or(0.0) >= BUSY_PCT, a.mem);
        let kb = (b.busy.unwrap_or(0.0) >= BUSY_PCT, b.mem);
        kb.cmp(&ka)
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: u64 = 1 << 30;

    fn other(name: &str, mem_gb: f64, busy: Option<f32>) -> Other {
        Other { name: name.into(), mem: (mem_gb * G as f64) as u64, busy, heavy: false }
    }

    #[test]
    fn instances() {
        assert_eq!(
            parse_instance("pid_98464_luid_0x00000004_0xB4B59506_phys_0_eng_3_engtype_3D"),
            Some((Some(98464), "luid_0x00000004_0xb4b59506".into(), Some("3d".into())))
        );
        assert_eq!(parse_instance("pid_57824_luid_0x00000000_0x00016e9b_phys_0"), Some((Some(57824), "luid_0x00000000_0x00016e9b".into(), None)));
        assert_eq!(parse_instance("luid_0x00000004_0xb4b59506_phys_0"), Some((None, "luid_0x00000004_0xb4b59506".into(), None)));
        assert_eq!(parse_instance("_Total"), None);
    }

    #[test]
    fn causes_and_texts() {
        let mut s = Snapshot { total: 32 * G, used: 23 * G, ours: 14 * G, others: vec![other("bench.exe", 8.2, Some(99.0)), other("dwm.exe", 0.4, Some(2.0))] };
        assert_eq!(s.cause(), Cause::OtherBusy);
        assert_eq!(s.others_text(), "bench.exe (8.2 GB, 99 %), dwm.exe (0.4 GB)");
        assert_eq!(s.busy_text(), "bench.exe (99 %, 8.2 GB)");
        assert_eq!(s.culprits(), vec!["bench.exe".to_string()]);
        s.used = 31 * G;
        assert_eq!(s.cause(), Cause::MemoryFull);
        assert_eq!(s.culprits(), vec!["bench.exe".to_string(), "dwm.exe".to_string()]);
        s.used = 20 * G;
        s.others[0].busy = Some(20.0);
        assert_eq!(s.cause(), Cause::Unknown);
        // small and idle programs are left out of the text
        s.others = vec![other("tiny.exe", 0.1, Some(0.0))];
        assert_eq!(s.others_text(), "");
    }

    #[test]
    fn heavy_after_samples_in_a_row() {
        let mut runs = Default::default();
        let snap = || Snapshot { total: 32 * G, used: 20 * G, ours: 14 * G, others: vec![other("bench.exe", 8.0, Some(95.0))] };
        for k in 1..=BUSY_SAMPLES {
            let mut s = snap();
            mark_heavy(&mut s, &mut runs);
            assert_eq!(s.others[0].heavy, k >= BUSY_SAMPLES);
        }
        let mut idle = snap();
        idle.others[0].busy = Some(5.0);
        mark_heavy(&mut idle, &mut runs);
        let mut s = snap();
        mark_heavy(&mut s, &mut runs);
        assert!(!s.others[0].heavy, "the count starts again after an idle sample");
    }

    #[test]
    fn pool_fits_beside_other_programs() {
        let want = 14000u64 << 20;
        // a 32 GB card with 9 GB held by others: the 14 GB pool fits
        let s = Snapshot { total: 32 * G, used: 9 * G, ours: 0, others: vec![] };
        assert_eq!(fit_pool(want, &s), (want, None));
        // 18 GB held by others: 32 - 18 - 4 = 10 GB
        let s = Snapshot { total: 32 * G, used: 18 * G + G / 2, ours: G / 2, others: vec![] };
        let (p, o) = fit_pool(want, &s);
        assert_eq!(o, Some(18 * G));
        assert_eq!(p, 10 * G / (500 << 20) * (500 << 20));
        // a full card: the floor
        let s = Snapshot { total: 8 * G, used: 8 * G, ours: 0, others: vec![] };
        assert_eq!(fit_pool(4000 << 20, &s), (1500 << 20, Some(8 * G)));
        // unknown card: unchanged
        assert_eq!(fit_pool(want, &Snapshot::default()), (want, None));
    }
}
