//! Video read-ahead decoding (FFmpeg), in the background: while frame N is displayed,
//! the next ones (in the playback direction) are decoded by a separate reader and stored,
//! converted, in the sequence RAM cache (`seq::ram_put`, same budget). Playback
//! only displays a frame once it is there (as for EXR sequences): no more computation
//! in the display, and a loop already played replays from RAM.

use crate::image_io::InputSpace;
use crate::seq;
use std::collections::HashMap;
use std::path::Path;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, OnceLock};

/// Frames prepared ahead in the playback direction.
pub const AHEAD: i32 = 32;

/// RAM cache key of a video frame, at a pyramid level (0 or 1).
pub fn key(path: &str, frame: i32, space: InputSpace, level: u32) -> String {
    format!("video|{path}|{frame}|{space:?}|{level}")
}

/// What the background thread must prepare (the latest order for a file replaces the previous one; the
/// frame on screen at full size is an order of its own, done first: the frames that follow stay asked).
#[derive(Clone, Debug)]
pub struct Plan {
    pub path: String,
    pub frames: Vec<i32>,
    pub space: InputSpace,
    pub level: u32,
    /// A format plugin's clip (camera RAW): read directly at the level, by several readers in
    /// parallel.
    pub raw: bool,
    /// Full-resolution size (check of the reduced size the plugin returns).
    pub full: (u32, u32),
    /// A format plugin's clip: how many of its frames may be read at once, the plugin's bound
    /// (0: as many as there are readers).
    pub at_once: usize,
    /// Cache filling while paused (the whole clip): stops once the cache is almost full. The
    /// frames just ahead of playback are decoded even then, pushing out the oldest ones;
    /// otherwise a clip longer than the cache stopped playback for good once it was full.
    pub fill: bool,
}

/// Readers in parallel for a format plugin's clips, and fewer for Blackmagic RAW: a reduced
/// 12K frame still weighs several hundred MB during decoding.
const RAW_THREADS: usize = 12;
const BRAW_THREADS: usize = 6;

struct RawQueue {
    jobs: Mutex<RawJobs>,
    cv: std::sync::Condvar,
}

#[derive(Default)]
struct RawJobs {
    queue: std::collections::VecDeque<(Plan, i32)>,
    /// Frames being read, per clip.
    busy: HashMap<String, usize>,
}

impl RawJobs {
    /// The next frame to read: the first in the queue whose clip is not already read as many
    /// times at once as its plugin allows (`Plan::at_once`). Frames of a clip so stay in order: a
    /// reader that would only wait for its turn at the plugin's door could be served after a
    /// later frame's.
    fn take(&mut self) -> Option<(Plan, i32)> {
        let i = self.queue.iter().position(|(p, _)| p.at_once == 0 || self.busy.get(&p.path).copied().unwrap_or(0) < p.at_once)?;
        let job = self.queue.remove(i)?;
        *self.busy.entry(job.0.path.clone()).or_insert(0) += 1;
        Some(job)
    }

    fn done(&mut self, path: &str) {
        if let Some(n) = self.busy.get_mut(path) {
            *n -= 1;
            if *n == 0 {
                self.busy.remove(path);
            }
        }
    }
}

fn raw_queue(braw: bool) -> &'static Arc<RawQueue> {
    static Q: OnceLock<Arc<RawQueue>> = OnceLock::new();
    static QB: OnceLock<Arc<RawQueue>> = OnceLock::new();
    let (cell, n, name) = if braw { (&QB, BRAW_THREADS, "braw") } else { (&Q, RAW_THREADS, "raw") };
    cell.get_or_init(|| {
        let q = Arc::new(RawQueue { jobs: Mutex::new(Default::default()), cv: std::sync::Condvar::new() });
        for k in 0..n {
            let q2 = q.clone();
            std::thread::Builder::new().name(format!("adam-{name}-prefetch-{k}")).spawn(move || raw_worker(q2)).ok();
        }
        q
    })
}

/// New RAW request: replaces this file's pending frames.
fn raw_submit(plan: Plan) {
    let q = raw_queue(Path::new(&plan.path).extension().is_some_and(|e| e.eq_ignore_ascii_case("braw")));
    let mut jobs = q.jobs.lock().unwrap();
    jobs.queue.retain(|(p, _)| p.path != plan.path || p.level != plan.level);
    if plan.level == 0 {
        // full resolution (the displayed frame when stopped, or playback forced at full
        // resolution): before read-ahead decoding at reduced sizes, its frames in their order
        // (pushed one by one to the front, the frame wanted first was read last)
        for &f in plan.frames.iter().rev() {
            jobs.queue.push_front((plan.clone(), f));
        }
    } else {
        for &f in &plan.frames {
            jobs.queue.push_back((plan.clone(), f));
        }
    }
    q.cv.notify_all();
}

fn raw_worker(q: Arc<RawQueue>) {
    let mut readers: HashMap<String, crate::KitReader> = HashMap::new();
    loop {
        let (plan, f) = {
            let mut jobs = q.jobs.lock().unwrap();
            loop {
                if let Some(j) = jobs.take() {
                    break j;
                }
                jobs = q.cv.wait(jobs).unwrap();
            }
        };
        // (whatever happens to the frame, its clip's count goes down and a waiting reader looks again)
        let finished = |q: &RawQueue| {
            q.jobs.lock().unwrap().done(&plan.path);
            q.cv.notify_all();
        };
        let k = key(&plan.path, f, plan.space, plan.level);
        {
            let mut fl = in_flight().lock().unwrap();
            if fl.contains(&k) || seq::ram_get(&k).is_some() || (plan.fill && !seq::ram_room()) {
                drop(fl);
                finished(&q);
                continue;
            }
            fl.insert(k.clone());
        }
        let trace = std::env::var_os("GEAR_COMP_PREFETCH_TRACE").is_some();
        let t0 = std::time::Instant::now();
        {
            if !readers.contains_key(&plan.path) {
                if readers.len() >= 2 {
                    readers.clear();
                }
                // opened one at a time (several simultaneous opens blocked one camera SDK)
                static OPEN: Mutex<()> = Mutex::new(());
                let _g = OPEN.lock().unwrap();
                match crate::KitReader::open(Path::new(&plan.path)) {
                    Ok(r) => {
                        // (the file may have been replaced since)
                        failed_frames().lock().unwrap().retain(|k, _| k.0 != plan.path);
                        failed_clips().lock().unwrap().remove(&plan.path);
                        readers.insert(plan.path.clone(), r);
                    }
                    Err(e) => {
                        if trace {
                            eprintln!("raw: cannot open: {e}");
                        }
                        failed_clips().lock().unwrap().insert(plan.path.clone(), e.to_string());
                    }
                }
            }
            if let Some(r) = readers.get_mut(&plan.path) {
                match r.level_tiles(f, plan.level, plan.full) {
                    Ok(d) => {
                        seq::ram_put(k.clone(), Arc::new(d), &plan.path, plan.level);
                        if trace {
                            eprintln!("raw: frame {f} level {} ready in {:.0} ms", plan.level, t0.elapsed().as_secs_f64() * 1e3);
                        }
                    }
                    Err(e) => {
                        if trace {
                            eprintln!("raw: frame {f}: {e}");
                        }
                        // (never in the cache: playback waiting for it is told, as for a movie's)
                        failed_frames().lock().unwrap().insert((plan.path.clone(), f), e.to_string());
                    }
                }
            }
        }
        in_flight().lock().unwrap().remove(&k);
        finished(&q);
    }
}

fn sender() -> &'static Mutex<Sender<Plan>> {
    static S: OnceLock<Mutex<Sender<Plan>>> = OnceLock::new();
    S.get_or_init(|| {
        let (tx, rx) = mpsc::channel();
        std::thread::Builder::new().name("adam-video-prefetch".into()).spawn(move || worker(rx)).ok();
        Mutex::new(tx)
    })
}

/// Requests preparation of these frames (replaces the previous request for this file).
pub fn request(plan: Plan) {
    if plan.raw {
        raw_submit(plan);
        return;
    }
    if let Ok(s) = sender().lock() {
        let _ = s.send(plan);
    }
}

/// Playback direction from the previous frame requested for this file (1 or −1).
pub fn direction(path: &str, frame: i32) -> i32 {
    static LAST: OnceLock<Mutex<HashMap<String, (i32, i32)>>> = OnceLock::new();
    let mut m = LAST.get_or_init(Default::default).lock().unwrap();
    let e = m.entry(path.to_string()).or_insert((frame, 1));
    if frame != e.0 {
        e.1 = if frame < e.0 { -1 } else { 1 };
        e.0 = frame;
    }
    e.1
}

/// Frames to prepare: `f` then the next ones in direction `dir`, looping over the range.
pub fn frames_ahead(f: i32, dir: i32, (a, b): (i32, i32)) -> Vec<i32> {
    let len = (b - a + 1).max(1);
    (0..AHEAD.min(len)).map(|k| a + (f - a + k * dir).rem_euclid(len)).collect()
}

/// The whole clip (or the range), from `f` in the playback direction: fill while paused.
pub fn frames_all(f: i32, dir: i32, (a, b): (i32, i32)) -> Vec<i32> {
    let len = (b - a + 1).max(1);
    (0..len).map(|k| a + (f - a + k * dir).rem_euclid(len)).collect()
}

/// Frames the read-ahead could not decode (a clip cut short, damaged packets), and why. They never reach the
/// cache: playback waiting for one stood still on the frame before, with nothing said.
fn failed_frames() -> &'static Mutex<HashMap<(String, i32), String>> {
    static S: OnceLock<Mutex<HashMap<(String, i32), String>>> = OnceLock::new();
    S.get_or_init(Default::default)
}

/// Clips the read-ahead could not open (moved away, a drive not there, not a movie), and why. Their frames
/// never came: playback of a Read given a first and last frame waited for ever, with nothing said.
fn failed_clips() -> &'static Mutex<HashMap<String, String>> {
    static S: OnceLock<Mutex<HashMap<String, String>>> = OnceLock::new();
    S.get_or_init(Default::default)
}

/// Why the read-ahead could not decode this frame, if it could not (forgotten when the clip is opened again).
pub fn failed(path: &str, frame: i32) -> Option<String> {
    if let Some(e) = failed_clips().lock().unwrap().get(path) {
        return Some(e.clone());
    }
    failed_frames().lock().unwrap().get(&(path.to_string(), frame)).cloned()
}

/// Is the frame already ready in the cache?
pub fn ready(path: &str, frame: i32, space: InputSpace, level: u32) -> bool {
    seq::ram_get(&key(path, frame, space, level)).is_some()
}

/// Decoded frames being converted (not yet in the cache): not to be decoded again.
fn in_flight() -> &'static Mutex<std::collections::HashSet<String>> {
    static S: OnceLock<Mutex<std::collections::HashSet<String>>> = OnceLock::new();
    S.get_or_init(Default::default)
}

/// A decoded frame to convert (conversion thread).
struct Job {
    key: String,
    path: String,
    level: u32,
    space: InputSpace,
    raw: adam_video::RawFrame,
}

/// Conversion thread: while it converts a frame, the decoding thread decodes the next one.
fn converter(rx: Receiver<Job>) {
    while let Ok(j) = rx.recv() {
        let t0 = std::time::Instant::now();
        let data = if j.level == 0 { crate::video_tiles(&j.raw, j.space) } else { crate::video_tiles_half(&j.raw, j.space) };
        let mb = data.data.len() * 4 / (1 << 20);
        seq::ram_put(j.key.clone(), Arc::new(data), &j.path, j.level);
        in_flight().lock().unwrap().remove(&j.key);
        seq::diag(|| format!("video convert {}: level {} in {:.0} ms ({mb} MB of tiles)", j.key, j.level, t0.elapsed().as_secs_f64() * 1e3));
    }
}

fn worker(rx: Receiver<Plan>) {
    let (jtx, jrx) = mpsc::sync_channel::<Job>(2);
    std::thread::Builder::new().name("adam-video-convert".into()).spawn(move || converter(jrx)).ok();
    let mut readers: HashMap<String, adam_video::Reader> = HashMap::new();
    // per file, and apart for its frame at full size
    let mut plans: HashMap<(String, bool), (Plan, usize)> = HashMap::new();
    loop {
        // new orders (without waiting if work remains)
        let busy = plans.values().any(|(p, i)| *i < p.frames.len());
        if !busy {
            match rx.recv() {
                Ok(p) => {
                    plans.insert((p.path.clone(), p.level == 0), (p, 0));
                }
                Err(_) => return,
            }
        }
        while let Ok(p) = rx.try_recv() {
            plans.insert((p.path.clone(), p.level == 0), (p, 0));
        }
        // a frame from the first file that has work (a frame at full size: it is waited for on screen)
        let Some(which) = plans.iter().filter(|(_, (p, i))| *i < p.frames.len()).max_by_key(|(k, _)| k.1).map(|(k, _)| k.clone()) else { continue };
        let path = which.0.clone();
        let (plan, i) = plans.get_mut(&which).unwrap();
        let f = plan.frames[*i];
        *i += 1;
        let (space, level) = (plan.space, plan.level);
        let k = key(&path, f, space, level);
        if in_flight().lock().unwrap().contains(&k) || seq::ram_get(&k).is_some() {
            continue;
        }
        if plan.fill && !seq::ram_room() {
            // cache almost full: filling stops here (read-ahead decoding goes on during playback)
            plan.frames.clear();
            continue;
        }
        if !readers.contains_key(&path) {
            match adam_video::Reader::open(Path::new(&path)) {
                Ok(r) => {
                    // (the file may have been replaced since)
                    failed_frames().lock().unwrap().retain(|k, _| k.0 != path);
                    failed_clips().lock().unwrap().remove(&path);
                    if readers.len() >= 4 {
                        readers.clear();
                    }
                    readers.insert(path.clone(), r);
                }
                Err(e) => {
                    failed_clips().lock().unwrap().insert(path.clone(), e.to_string());
                    plans.remove(&which);
                    continue;
                }
            }
        }
        let Some(reader) = readers.get_mut(&path) else { continue };
        let t0 = std::time::Instant::now();
        match reader.frame(f) {
            Ok(raw) => {
                let t_dec = t0.elapsed();
                in_flight().lock().unwrap().insert(k.clone());
                let _ = jtx.send(Job { key: k.clone(), path: path.clone(), level, space, raw });
                seq::diag(|| format!("video decode {k}: {:.0} ms, then {:.0} ms waiting for the converter", t_dec.as_secs_f64() * 1e3, (t0.elapsed() - t_dec).as_secs_f64() * 1e3));
            }
            Err(e) => {
                seq::diag(|| format!("video decode {k}: error {e}"));
                failed_frames().lock().unwrap().insert((path.clone(), f), e.to_string());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(path: &str, at_once: usize) -> Plan {
        Plan { path: path.into(), frames: Vec::new(), space: InputSpace::AcesCg, level: 1, raw: true, full: (0, 0), at_once, fill: false }
    }

    /// A clip whose plugin allows two reads at once gets two of its frames started, in order;
    /// the readers left take other clips' frames, and the clip's next frame when one is done.
    #[test]
    fn a_clip_is_read_as_many_times_at_once_as_its_plugin_allows() {
        let mut jobs = RawJobs::default();
        for f in 1..=4 {
            jobs.queue.push_back((plan("a", 2), f));
        }
        jobs.queue.push_back((plan("free", 0), 1));
        jobs.queue.push_back((plan("free", 0), 2));
        let took = |jobs: &mut RawJobs| jobs.take().map(|(p, f)| (p.path, f));
        assert_eq!(took(&mut jobs), Some(("a".into(), 1)));
        assert_eq!(took(&mut jobs), Some(("a".into(), 2)));
        // "a" has its two reads: a clip with no figure goes on, as many at once as there are readers
        assert_eq!(took(&mut jobs), Some(("free".into(), 1)));
        assert_eq!(took(&mut jobs), Some(("free".into(), 2)));
        assert_eq!(took(&mut jobs), None);
        jobs.done("a");
        assert_eq!(took(&mut jobs), Some(("a".into(), 3)));
        assert_eq!(took(&mut jobs), None);
        jobs.done("a");
        jobs.done("a");
        assert_eq!(took(&mut jobs), Some(("a".into(), 4)));
        for _ in 0..3 {
            jobs.done("a");
        }
        jobs.done("free");
        jobs.done("free");
        assert!(jobs.busy.is_empty() && jobs.queue.is_empty());
    }
}
