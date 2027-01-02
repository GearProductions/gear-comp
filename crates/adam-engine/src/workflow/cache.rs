//! Results of the Add-on Task runs on disk: `<cache_dir>/workflows/<key>/f%04d.exr` (EXR half,
//! ACEScg, one per frame of the range, numbered from 0) and `job.json` (what made them). The key
//! comes from everything the result depends on: the workflow (its graph and manifest), the
//! node's settings, the range, and the clips that went in. A job writes into `<key>.tmp` and
//! renames it at the end, so a folder with a `job.json` is always complete.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};

/// Root of the results: `GEAR_COMP_CACHE` or the platform's cache folder, `workflows/` inside.
pub fn root() -> PathBuf {
    adam_core::platform::cache_dir().join("workflows")
}

pub fn dir(key: &str) -> PathBuf {
    root().join(key)
}

/// A path into the cache as a scene should name it: through `$GEAR_COMP_CACHE` when the cache is the
/// one that variable names (shared storage reached by another path on a render node), the path
/// itself otherwise. Scene paths expand the variable when opened (`paths::resolve`).
pub fn portable_path(path: &str) -> String {
    portable_path_under(path, std::env::var("GEAR_COMP_CACHE").ok().as_deref())
}

/// `portable_path` for a given value of the variable (None: not set).
pub fn portable_path_under(path: &str, var: Option<&str>) -> String {
    let Some(base) = var.map(|v| v.trim().replace('\\', "/")).filter(|v| !v.is_empty()) else {
        return path.to_string();
    };
    let base = base.trim_end_matches('/');
    let p = path.replace('\\', "/");
    if p.len() > base.len() && crate::paths::same(&p[..base.len()], base) && p[base.len()..].starts_with('/') {
        format!("$GEAR_COMP_CACHE{}", &p[base.len()..])
    } else {
        path.to_string()
    }
}

/// Where a job writes before the rename: its own folder, so that a cancelled run's cleanup never
/// touches the run that replaced it.
pub fn tmp_dir(key: &str, job_id: &str) -> PathBuf {
    root().join(format!("{key}.{job_id}.tmp"))
}

/// Working folder of a job (exported frames, downloads), removed at its end.
pub fn spool_dir(job_id: &str) -> PathBuf {
    root().join("jobs").join(job_id)
}

/// The frame file of index `idx` (0 = the range's first frame).
pub fn frame_file(dir: &Path, idx: usize) -> PathBuf {
    dir.join(format!("f{idx:04}.exr"))
}

/// What a result folder holds and how it was made.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct JobInfo {
    pub key: String,
    /// The run that made this result (a run under the same key makes another).
    pub job_id: String,
    /// The seed drawn for a "seed" setting left at −1.
    pub seed: Option<i64>,
    /// The add-on and its task, the task's name, the add-on's version.
    pub workflow: String,
    pub name: String,
    pub version: String,
    pub server: String,
    /// Frames of the range, and the plate's size (the frames' size).
    pub first: i32,
    pub last: i32,
    pub width: u32,
    pub height: u32,
    /// The node's settings at the run, and what the add-on said of it.
    pub params: Value,
    pub inputs: Vec<String>,
    /// Unix seconds at the start, and how long the run took.
    pub started: u64,
    pub seconds: f64,
}

impl JobInfo {
    pub fn frames(&self) -> usize {
        (self.last - self.first + 1).max(0) as usize
    }
}

pub fn write_info(dir: &Path, info: &JobInfo) -> Result<(), String> {
    let text = serde_json::to_string_pretty(info).map_err(|e| e.to_string())?;
    let p = dir.join("job.json");
    std::fs::write(&p, text).map_err(|e| format!("{}: {e}", p.display()))
}

/// Makes the folder a run filled the result of its key, in place of one made before: that one is
/// set aside, comes back if the new one cannot take its place, and is removed last.
pub fn publish(made: &Path, info: &JobInfo) -> Result<(), String> {
    let done = publish_in(&root(), made, info);
    refresh(&info.key);
    done
}

fn publish_in(root: &Path, made: &Path, info: &JobInfo) -> Result<(), String> {
    write_info(made, info)?;
    let place = root.join(&info.key);
    // (the name of a run's leftover: `sweep` removes it if this program ends here)
    let aside = root.join(format!("{}.{}-before.tmp", info.key, info.job_id));
    let before = place.exists();
    if before {
        std::fs::rename(&place, &aside).map_err(|e| format!("cannot replace {}: {e}", place.display()))?;
    }
    if let Err(e) = std::fs::rename(made, &place) {
        if before {
            let _ = std::fs::rename(&aside, &place);
        }
        return Err(format!("cannot move the result into {}: {e}", place.display()));
    }
    let _ = std::fs::remove_dir_all(&aside);
    Ok(())
}

pub fn read_info(dir: &Path) -> Result<JobInfo, String> {
    let p = dir.join("job.json");
    let text = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", p.display()))
}

/// Memo of the folders looked at. A missing result is looked for again after a second; a found
/// one too, but cheaply: its `job.json`'s date and size (a result replaced by the farm or by
/// another Gear Comp is a new file) say whether it is still the same, and the folder is read
/// again only when they moved.
struct Known {
    info: Option<Arc<JobInfo>>,
    at: Instant,
    stamp: Option<(SystemTime, u64)>,
}

/// Date and size of a result folder's `job.json` (None: no result there).
fn stamp(dir: &Path) -> Option<(SystemTime, u64)> {
    let m = std::fs::metadata(dir.join("job.json")).ok()?;
    Some((m.modified().ok()?, m.len()))
}

fn memo() -> &'static Mutex<HashMap<String, Known>> {
    static M: OnceLock<Mutex<HashMap<String, Known>>> = OnceLock::new();
    M.get_or_init(|| Mutex::new(HashMap::new()))
}

const RECHECK: Duration = Duration::from_secs(1);

/// Is the result of `key` on disk, complete? Its description then.
pub fn ready(key: &str) -> Option<Arc<JobInfo>> {
    ready_in(&root(), key)
}

/// `ready` under another results root (tests).
pub fn ready_in(root: &Path, key: &str) -> Option<Arc<JobInfo>> {
    if key.is_empty() {
        return None;
    }
    let d = root.join(key);
    let memo_key = d.to_string_lossy().to_string();
    let mut m = memo().lock().unwrap();
    if let Some(k) = m.get_mut(&memo_key) {
        if k.at.elapsed() < RECHECK {
            return k.info.clone();
        }
        if k.info.is_some() && stamp(&d) == k.stamp {
            k.at = Instant::now();
            return k.info.clone();
        }
    }
    let stamp = stamp(&d);
    // complete only with every frame of the range there
    let info = read_info(&d).ok().filter(|i| i.frames() > 0 && (0..i.frames()).all(|k| frame_file(&d, k).is_file())).map(Arc::new);
    m.insert(memo_key, Known { info: info.clone(), at: Instant::now(), stamp });
    info
}

/// A result just written (or removed): the memo follows.
pub fn refresh(key: &str) {
    refresh_in(&root(), key);
}

pub fn refresh_in(root: &Path, key: &str) {
    memo().lock().unwrap().remove(&root.join(key).to_string_lossy().to_string());
}

/// Removes the folders a crash or a closed Gear Comp left behind: results being written
/// (`<key>.<job>.tmp`) and spools (`jobs/<job>`) with nothing changed in them for `max_age`
/// (a live run of another Gear Comp writes into its folders all along).
pub fn sweep(max_age: Duration) {
    sweep_in(&root(), max_age);
}

pub fn sweep_in(root: &Path, max_age: Duration) {
    sweep_at(root, max_age, SystemTime::now());
}

/// [`sweep_in`] as if it were `now` (a test does not wait, nor depend on how fast it runs).
fn sweep_at(root: &Path, max_age: Duration, now: SystemTime) {
    // (a run's spool holds a folder per input and what the add-on writes: all of it counts)
    fn newest(dir: &Path) -> Option<SystemTime> {
        let mut t = std::fs::metadata(dir).and_then(|m| m.modified()).ok();
        for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let inside = e.file_type().is_ok_and(|f| f.is_dir());
            t = t.max(if inside { newest(&e.path()) } else { e.metadata().and_then(|m| m.modified()).ok() });
        }
        t
    }
    let stale = |dir: &Path| newest(dir).and_then(|t| now.duration_since(t).ok()).is_some_and(|age| age >= max_age);
    let mut candidates: Vec<PathBuf> = std::fs::read_dir(root)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir() && p.extension().is_some_and(|x| x == "tmp"))
        .collect();
    candidates.extend(std::fs::read_dir(root.join("jobs")).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_dir()));
    for p in candidates {
        if stale(&p) {
            let _ = std::fs::remove_dir_all(&p);
        }
    }
}

/// One run per result at a time, on this machine or over a shared cache (a farm's chunks each
/// rendering the same scene would each run the same job, and the last one's rename would pull
/// the frames from under the others): an OS lock on `<key>.lock`, released when the `Lock` goes.
/// The file itself stays: removing it would let a waiter lock a file that no longer exists.
pub struct Lock {
    _file: std::fs::File,
    pub key: String,
}

impl std::fmt::Debug for Lock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Lock({})", self.key)
    }
}

/// Takes the lock of `key` now: None when another run holds it.
pub fn try_lock(key: &str) -> Result<Option<Lock>, String> {
    try_lock_in(&root(), key)
}

pub fn try_lock_in(root: &Path, key: &str) -> Result<Option<Lock>, String> {
    std::fs::create_dir_all(root).map_err(|e| format!("{}: {e}", root.display()))?;
    let p = root.join(format!("{key}.lock"));
    let f = std::fs::File::options().read(true).write(true).create(true).truncate(false).open(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    match f.try_lock() {
        Ok(()) => Ok(Some(Lock { _file: f, key: key.to_string() })),
        Err(std::fs::TryLockError::WouldBlock) => Ok(None),
        Err(std::fs::TryLockError::Error(e)) => Err(format!("{}: {e}", p.display())),
    }
}

/// Removes the result of `key` from disk (the node passes its input through again until the next
/// run). Returns whether there was one; nothing to remove is not an error.
pub fn forget(key: &str) -> Result<bool, String> {
    if key.is_empty() {
        return Ok(false);
    }
    let d = dir(key);
    let existed = d.is_dir();
    if existed {
        std::fs::remove_dir_all(&d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    refresh(key);
    Ok(existed)
}

/// The frame files of a result folder as a sequence pattern (what a Read of the result opens).
pub fn frame_pattern(dir: &Path) -> String {
    dir.join("f####.exr").to_string_lossy().replace('\\', "/")
}

/// The frame files of a result folder (`f0000.exr`…), in order.
pub fn frame_files(dir: &Path) -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut files: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            let name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
            name.strip_prefix('f').and_then(|n| n.strip_suffix(".exr")).is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
        })
        .collect();
    files.sort();
    files
}

/// `name` as a part of a file name on every system: ASCII letters, digits, `-` and `_` kept,
/// anything else `_`.
pub fn file_name_part(name: &str) -> String {
    name.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect()
}

/// Copies a result folder (its frames and `job.json`) to `dest`. A new folder is filled under a
/// temporary name and renamed once complete; into an existing one, each file goes through a
/// temporary name, and a file already there with the same size is left. Returns how many frames
/// `dest` holds.
pub fn copy_result(src: &Path, dest: &Path) -> Result<usize, String> {
    let frames = frame_files(src);
    if frames.is_empty() {
        return Err(format!("{}: no frames in the result folder", src.display()));
    }
    let mut files = frames.clone();
    files.push(src.join("job.json"));
    let err = |p: &Path, e: std::io::Error| format!("{}: {e}", p.display());
    let tag = format!("tmp-{}", std::process::id());
    if dest.is_dir() {
        for f in &files {
            let to = dest.join(f.file_name().unwrap_or_default());
            let size = std::fs::metadata(f).map_err(|e| err(f, e))?.len();
            if std::fs::metadata(&to).is_ok_and(|m| m.is_file() && m.len() == size) {
                continue;
            }
            let tmp = to.with_extension(format!("{}.{tag}", to.extension().unwrap_or_default().to_string_lossy()));
            std::fs::copy(f, &tmp).map_err(|e| err(&tmp, e))?;
            std::fs::rename(&tmp, &to).map_err(|e| {
                let _ = std::fs::remove_file(&tmp);
                err(&to, e)
            })?;
        }
    } else {
        let parent = dest.parent().ok_or_else(|| format!("{}: no parent folder", dest.display()))?;
        std::fs::create_dir_all(parent).map_err(|e| err(parent, e))?;
        let tmp = parent.join(format!("{}.{tag}", dest.file_name().unwrap_or_default().to_string_lossy()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).map_err(|e| err(&tmp, e))?;
        let filled = files.iter().try_for_each(|f| {
            let to = tmp.join(f.file_name().unwrap_or_default());
            std::fs::copy(f, &to).map(|_| ()).map_err(|e| err(&to, e))
        });
        if let Err(e) = filled.and_then(|_| std::fs::rename(&tmp, dest).map_err(|e| err(dest, e))) {
            let _ = std::fs::remove_dir_all(&tmp);
            return Err(e);
        }
    }
    Ok(frame_files(dest).len())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("adam_wf_cache_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn result(dir: &Path, key: &str, job_id: &str) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(frame_file(dir, 0), b"exr").unwrap();
        write_info(dir, &JobInfo { key: key.into(), job_id: job_id.into(), first: 1, last: 1, ..Default::default() }).unwrap();
    }

    /// A result replaced on disk by another run (the farm, another Gear Comp) is seen within
    /// a second, from its job.json's date and size; an unchanged one is served from the memo.
    #[test]
    fn ready_sees_a_result_replaced_on_disk() {
        let root = temp("replaced");
        assert!(ready_in(&root, "k").is_none());
        result(&root.join("k"), "k", "job-a");
        std::thread::sleep(RECHECK + Duration::from_millis(50));
        assert_eq!(ready_in(&root, "k").unwrap().job_id, "job-a");
        assert_eq!(ready_in(&root, "k").unwrap().job_id, "job-a", "from the memo");
        // replaced the way a run does it: a new folder renamed over the old one
        let tmp = root.join("k.job-b.tmp");
        result(&tmp, "k", "job-b");
        std::fs::remove_dir_all(root.join("k")).unwrap();
        std::fs::rename(&tmp, root.join("k")).unwrap();
        std::thread::sleep(RECHECK + Duration::from_millis(50));
        assert_eq!(ready_in(&root, "k").unwrap().job_id, "job-b", "the new run's result");
        std::fs::remove_dir_all(root.join("k")).unwrap();
        std::thread::sleep(RECHECK + Duration::from_millis(50));
        assert!(ready_in(&root, "k").is_none(), "gone");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// One runner per result key: the second asker gets None until the first lets go.
    #[test]
    fn a_result_key_has_one_runner_at_a_time() {
        let root = temp("lock");
        let first = try_lock_in(&root, "k").unwrap().expect("free");
        assert!(try_lock_in(&root, "k").unwrap().is_none(), "held");
        assert!(try_lock_in(&root, "other").unwrap().is_some(), "another key is free");
        drop(first);
        // released with its holder; a process another test starts at that moment can share the
        // file for an instant (between its fork and its exec): the release may take that long
        let released = (0..100).any(|_| try_lock_in(&root, "k").unwrap().is_some() || {
            std::thread::sleep(Duration::from_millis(20));
            false
        });
        assert!(released, "released with its holder");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A result path is written through `$GEAR_COMP_CACHE` when the cache is the folder that variable
    /// names (whatever the slashes and the case on Windows), as it is otherwise.
    #[test]
    fn portable_paths_name_the_shared_cache_through_the_variable() {
        let p = r"\\server\cache\workflows\abc\f####.exr";
        assert_eq!(portable_path_under(p, Some(r"\\server\cache")), "$GEAR_COMP_CACHE/workflows/abc/f####.exr");
        assert_eq!(portable_path_under(p, Some("//server/cache/")), "$GEAR_COMP_CACHE/workflows/abc/f####.exr");
        assert_eq!(portable_path_under(p, None), p, "no variable: the path as it is");
        assert_eq!(portable_path_under(p, Some("  ")), p);
        assert_eq!(portable_path_under(p, Some("D:/other")), p, "another folder: the path as it is");
        assert_eq!(portable_path_under("//server/cache", Some("//server/cache")), "//server/cache", "the folder itself is not inside it");
        assert_eq!(portable_path_under("//server/cache2/x.exr", Some("//server/cache")), "//server/cache2/x.exr", "a longer name is not inside it");
        if cfg!(windows) {
            assert_eq!(portable_path_under("C:/Adam-Cache/workflows/k/f0001.exr", Some("c:/adam-cache")), "$GEAR_COMP_CACHE/workflows/k/f0001.exr");
        }
    }

    #[test]
    fn info_round_trip_and_readiness() {
        let d = std::env::temp_dir().join(format!("adam_wf_cache_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let info = JobInfo {
            key: "k".into(),
            workflow: "w".into(),
            first: 1,
            last: 2,
            width: 4,
            height: 2,
            ..Default::default()
        };
        write_info(&d, &info).unwrap();
        assert_eq!(read_info(&d).unwrap(), info);
        assert_eq!(info.frames(), 2);
        assert!(ready("").is_none());
        assert!(ready("no-such-key-00000000000000000000").is_none());
        let _ = std::fs::remove_dir_all(&d);
        assert_eq!(tmp_dir("k", "j1").file_name().unwrap().to_string_lossy(), "k.j1.tmp");
        assert_ne!(tmp_dir("k", "j1"), tmp_dir("k", "j2"), "one folder per run");
    }

    /// A result is ready only with every frame there; a frame gone makes it not ready again
    /// once the memo is refreshed.
    #[test]
    fn readiness_needs_every_frame() {
        let root = std::env::temp_dir().join(format!("adam_wf_ready_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let key = "abcdef0123456789abcdef0123456789";
        let d = root.join(key);
        std::fs::create_dir_all(&d).unwrap();
        write_info(&d, &JobInfo { key: key.into(), job_id: "j".into(), first: 1, last: 2, width: 4, height: 2, ..Default::default() }).unwrap();
        std::fs::write(frame_file(&d, 0), b"x").unwrap();
        assert!(ready_in(&root, key).is_none(), "one frame of two");
        std::fs::write(frame_file(&d, 1), b"x").unwrap();
        refresh_in(&root, key);
        assert_eq!(ready_in(&root, key).map(|i| i.job_id.clone()), Some("j".to_string()));
        std::fs::remove_file(frame_file(&d, 1)).unwrap();
        assert!(ready_in(&root, key).is_some(), "the memo keeps a complete result until told");
        refresh_in(&root, key);
        assert!(ready_in(&root, key).is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A new result takes the old one's place; one that cannot leaves the old one there.
    #[test]
    fn a_result_is_replaced_only_by_another() {
        let root = temp("publish");
        let info = |job: &str| JobInfo { key: "k".into(), job_id: job.into(), first: 1, last: 1, ..Default::default() };
        let now = || read_info(&root.join("k")).unwrap().job_id;
        for job in ["a", "b"] {
            let made = root.join(format!("k.{job}.tmp"));
            result(&made, "k", job);
            publish_in(&root, &made, &info(job)).unwrap();
            assert_eq!(now(), job);
        }
        assert!(publish_in(&root, &root.join("k.c.tmp"), &info("c")).is_err(), "nothing was made");
        assert_eq!(now(), "b");
        assert_eq!(std::fs::read_dir(&root).unwrap().count(), 1, "nothing is left beside it");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Folders of runs that never ended are swept once old enough; a fresh one stays.
    #[test]
    fn sweep_removes_old_leftovers() {
        let root = std::env::temp_dir().join(format!("adam_wf_sweep_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for d in ["k1.j1.tmp", "jobs/j1", "k2"] {
            std::fs::create_dir_all(root.join(d)).unwrap();
            std::fs::write(root.join(d).join("x.raw"), b"x").unwrap();
        }
        let hour = Duration::from_secs(3600);
        sweep_in(&root, hour);
        assert!(root.join("k1.j1.tmp").is_dir() && root.join("jobs/j1").is_dir(), "fresh folders stay");
        sweep_at(&root, hour, SystemTime::now() + 2 * hour);
        assert!(!root.join("k1.j1.tmp").exists() && !root.join("jobs/j1").exists(), "old leftovers go");
        assert!(root.join("k2").is_dir(), "a result folder is never swept");
        // a run that still writes, deep in its spool, under an old folder
        let live = root.join("jobs/j2");
        std::fs::create_dir_all(live.join("in/clip")).unwrap();
        std::thread::sleep(Duration::from_millis(100));
        let file = live.join("in/clip/x.npy");
        std::fs::write(&file, b"x").unwrap();
        let changed = |p: &Path| std::fs::metadata(p).unwrap().modified().unwrap();
        let between = changed(&file).duration_since(changed(&live)).unwrap() / 2;
        assert!(!between.is_zero(), "the folder is older than what is written inside it");
        sweep_at(&root, hour + between, changed(&file) + hour);
        assert!(live.is_dir(), "what is written inside a run's folders keeps it");
        sweep_at(&root, hour, changed(&file) + 2 * hour);
        assert!(!live.exists(), "nothing written for an hour");
        let _ = std::fs::remove_dir_all(&root);
    }
}
