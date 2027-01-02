//! Backups of the open scene, and their restore. Each running Gear Comp (a session: machine, process,
//! start time) writes its own backup and only ever removes its own: beside the scene
//! (`Scene.backup.<session>.<ext>`; the scene's own file is never touched), or in the data folder's
//! `backup/` for an untitled scene (`sans_titre-<session>.backup.gcomp`). Two artists, or two
//! Adams, on one scene never share a file, so none can overwrite or delete another's work. It is
//! written in the background a few seconds after a change (QUIET_SECS of quiet, or MAX_SECS after
//! the previous backup while the user keeps editing). A proper end removes it: saving, leaving the
//! scene for a new or another one, quitting; a write still in progress is waited for first, so
//! the removal never races it.
//!
//! A session holds each of its backups with an exclusive lock on a file beside it
//! (`<backup>.lock`), for as long as the backup exists. The operating system releases the lock
//! when the process ends, a crash included, and file servers honour it: a backup whose lock can be
//! taken belongs to a session that is gone, and Gear Comp offers to restore it (at the next start, or
//! when its scene is opened). No clock, process number or heartbeat is involved. Backups of
//! earlier versions (`Scene.backup.<ext>`, `sans_titre[-<pid>].backup.<ext>`) have no lock: they are
//! offered as before. (After a lost graphics card, gpu_lost.rs writes its emergency copy at this
//! session's place and the restarted Gear Comp takes it over: `adopt`.)

use crate::i18n::{fill, t};
use crate::App;
use adam_core::scene;
use eframe::egui;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::SystemTime;

/// Seconds of quiet after the last change before the backup is written.
pub const QUIET_SECS: f64 = 5.0;
/// Seconds after the previous backup when one is written anyway, however busy the user.
pub const MAX_SECS: f64 = 60.0;
/// Seconds between two comparisons of the scene with its last backup (each one reads the whole
/// scene text).
const CHECK_SECS: f64 = 1.0;

/// Last backup written (recalled in the crash window).
static LAST_WRITTEN: Mutex<Option<PathBuf>> = Mutex::new(None);
/// Numbering of this process's temporary files: a background write and an emergency copy of the
/// same backup never share one.
static TMP_SEQ: AtomicU32 = AtomicU32::new(0);
/// The locks this session holds: one open, locked `<backup>.lock` per backup of its own.
static LOCKS: Mutex<Vec<(PathBuf, File)>> = Mutex::new(Vec::new());

pub fn last_written() -> Option<PathBuf> {
    LAST_WRITTEN.lock().ok().and_then(|b| b.clone())
}

/// This session's name in its backups' file names: machine, process and start time
/// (`GEAR-WS12-4242-1793011200`), unique even when Windows gives a process number again.
pub fn session() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| {
        let host: String = adam_core::platform::host_name().chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
        let start = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        format!("{host}-{}-{start}", std::process::id())
    })
}

/// "process N on MACHINE" from a session name, for messages (the name itself if it is not one).
fn session_label(s: &str) -> String {
    let mut parts = s.rsplitn(3, '-');
    match (parts.next(), parts.next(), parts.next()) {
        (Some(_start), Some(pid), Some(host)) => format!("process {pid} on {host}"),
        _ => s.to_string(),
    }
}

/// Folder of the untitled scenes' backups (`%LOCALAPPDATA%\GearComp\backup`).
pub fn untitled_dir() -> PathBuf {
    adam_core::platform::data_dir().join("backup")
}

/// This session's backup of a scene: next to it (`Scene.backup.<session>.<ext>`, the scene is
/// never overwritten), or its untitled backup if the scene has no file yet.
pub fn path_for(scene: Option<&Path>) -> PathBuf {
    match scene {
        Some(p) => p.with_file_name(format!("{}.backup.{}.{}", scene_stem(p), session(), scene::copy_extension(p))),
        None => untitled_dir().join(format!("sans_titre-{}.backup.{}", session(), scene::EXT)),
    }
}

/// This session's backup of the scene in the tab numbered `slot` (scene_tabs.rs): a scene with a
/// file has one backup beside it whatever its tab (a file is open in one tab at most); the
/// untitled scene of the first tab keeps `path_for`'s name, those of the others add their tab's
/// number (`sans_titre-<session>-<slot>.backup.gcomp`, which still reads as this session's).
pub fn path_for_slot(scene: Option<&Path>, slot: u32) -> PathBuf {
    match (scene, slot) {
        (None, s) if s > 0 => untitled_dir().join(format!("sans_titre-{}-{s}.backup.{}", session(), scene::EXT)),
        _ => path_for(scene),
    }
}

fn scene_stem(p: &Path) -> String {
    p.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "scene".into())
}

fn backup_stem(name: &str) -> Option<&str> {
    let path = Path::new(name);
    if !scene::is_scene(path) {
        return None;
    }
    path.file_stem()?.to_str()
}

/// The session a scene backup's file name (beside the scene `stem`) belongs to: `Some(Some(s))`
/// for `<stem>.backup.<s>.<ext>`, `Some(None)` for the single `<stem>.backup.<ext>` of earlier
/// versions, `None` for any other file (temporary files and locks included).
pub fn scene_backup_owner(stem: &str, name: &str) -> Option<Option<String>> {
    let rest = backup_stem(name)?.strip_prefix(stem)?.strip_prefix(".backup")?;
    match rest.strip_prefix('.') {
        None if rest.is_empty() => Some(None),
        Some(s) if is_session(s) => Some(Some(s.to_string())),
        _ => None,
    }
}

/// Whether `s` reads as a session name (`<machine>-<process>-<start>`).
fn is_session(s: &str) -> bool {
    let mut parts = s.rsplitn(3, '-');
    matches!((parts.next(), parts.next(), parts.next()), (Some(a), Some(b), Some(h)) if !h.is_empty() && a.parse::<u64>().is_ok() && b.parse::<u32>().is_ok())
}

/// Who an untitled backup's file name belongs to: a session (`sans_titre-<session>.backup.gcomp`),
/// an earlier version's process (`sans_titre-<pid>.backup.<ext>`), or nobody (the single
/// `sans_titre.backup.<ext>` of the first versions); None for any other file.
#[derive(Debug, PartialEq)]
pub enum UntitledOwner {
    Session(String),
    Process(u32),
    Nobody,
}

pub fn untitled_owner(name: &str) -> Option<UntitledOwner> {
    let rest = backup_stem(name)?.strip_prefix("sans_titre")?.strip_suffix(".backup")?;
    match rest.strip_prefix('-') {
        None if rest.is_empty() => Some(UntitledOwner::Nobody),
        Some(s) if is_session(s) => Some(UntitledOwner::Session(s.to_string())),
        Some(pid) => pid.parse().ok().map(UntitledOwner::Process),
        _ => None,
    }
}

/// The lock file of a backup, beside it (`<backup>.lock`).
pub fn lock_path(backup: &Path) -> PathBuf {
    let name = backup.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    backup.with_file_name(format!("{name}.lock"))
}

/// The owner file earlier builds of this branch wrote beside a backup (removed with it).
fn old_owner_path(backup: &Path) -> PathBuf {
    let name = backup.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    backup.with_file_name(format!("{name}.owner"))
}

/// This session holds `backup` (its lock taken, kept until `release`). An error when the lock
/// cannot be taken: the backup is then written all the same, only unprotected.
fn hold(backup: &Path) -> std::io::Result<()> {
    let mut locks = LOCKS.lock().map_err(|_| std::io::Error::other("lock table poisoned"))?;
    if locks.iter().any(|(p, _)| same_file(p, backup)) {
        return Ok(());
    }
    if let Some(d) = backup.parent() {
        std::fs::create_dir_all(d)?;
    }
    let f = File::options().read(true).write(true).create(true).truncate(false).open(lock_path(backup))?;
    f.try_lock().map_err(|e| std::io::Error::other(format!("{}: {e}", lock_path(backup).display())))?;
    locks.push((backup.to_path_buf(), f));
    Ok(())
}

/// This session lets go of `backup`: its lock released and its lock file removed.
fn release(backup: &Path) {
    let held = LOCKS.lock().ok().and_then(|mut l| l.iter().position(|(p, _)| same_file(p, backup)).map(|i| l.remove(i)));
    if let Some((_, f)) = held {
        drop(f);
        let _ = std::fs::remove_file(lock_path(backup));
    }
}

/// Whether a running session holds `backup`: this one, or another whose lock is still taken (on
/// this machine or another, over a share). Without a lock file (an earlier version's backup, or
/// its session ended between the backup and the lock): none.
pub fn held(backup: &Path) -> bool {
    if LOCKS.lock().is_ok_and(|l| l.iter().any(|(p, _)| same_file(p, backup))) {
        return true;
    }
    match File::options().read(true).write(true).open(lock_path(backup)) {
        Err(_) => false,
        Ok(f) => match f.try_lock() {
            Ok(()) => false,
            Err(std::fs::TryLockError::WouldBlock) => true,
            // a lock that cannot be asked about: kept, rather than offered over a live session
            Err(_) => true,
        },
    }
}

/// The backup `from` of a session that is gone (a crash, the one a lost graphics card ended)
/// becomes this session's backup of `scene` (None: the untitled scene): removed at this session's
/// proper end, offered again after a crash. Returns where the file is now (where it was, if it
/// could not be moved). An unmarked one (`unmarked`) is copied instead and stays where it is.
pub fn adopt(from: &Path, scene: Option<&Path>) -> PathBuf {
    adopt_in(from, scene, 0)
}

/// `adopt` for the scene of the tab numbered `slot` (`path_for_slot`).
pub fn adopt_in(from: &Path, scene: Option<&Path>, slot: u32) -> PathBuf {
    let mine = path_for_slot(scene, slot);
    if same_file(from, &mine) {
        let _ = hold(&mine);
        return mine;
    }
    if let Some(d) = mine.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    // held first, so no other session sees the moved file unheld
    let _ = hold(&mine);
    // a file named like an earlier version's backup may be the user's own: copied, left in place
    if scene.is_some_and(|s| unmarked(s, from)) {
        return match std::fs::copy(from, &mine) {
            Ok(_) => mine,
            Err(_) => {
                release(&mine);
                from.to_path_buf()
            }
        };
    }
    match std::fs::rename(from, &mine) {
        Ok(()) => {
            let _ = std::fs::remove_file(lock_path(from));
            let _ = std::fs::remove_file(old_owner_path(from));
            mine
        }
        Err(_) => {
            release(&mine);
            from.to_path_buf()
        }
    }
}

/// Whether to write a backup now: the scene changed since the last one, no render is running (its
/// frames must not wait on a scene write), and either the user paused for QUIET_SECS or the last
/// backup is MAX_SECS old.
pub fn due(changed: bool, since_change: f64, since_backup: f64, rendering: bool) -> bool {
    changed && !rendering && (since_change >= QUIET_SECS || since_backup >= MAX_SECS)
}

/// When to write the backup, from the scene text the history keeps (`App::snapshot`, refreshed at
/// the end of each action): compared once a second, which costs nothing noticeable. Also the
/// write in progress, so that nothing removes the backup under it.
#[derive(Default)]
pub struct Timer {
    /// Scene text of the last backup written, or of the scene as saved or opened: nothing to back
    /// up while the scene still reads the same.
    last: String,
    /// Scene text at the last comparison, and the time it last differed.
    seen: String,
    changed_at: f64,
    /// Time of the last backup, and of the last comparison (the frame loop's time, seconds).
    written_at: f64,
    checked_at: f64,
    /// The write in progress: its thread (true once the file is in place), the scene text it
    /// holds and the time it started.
    pending: Option<(JoinHandle<bool>, String, f64)>,
    /// The last write failed, at this time: the next try waits MAX_SECS (a log line a second
    /// otherwise), and the scene stays due.
    failed_at: Option<f64>,
}

impl Timer {
    /// The scene reads `text` and needs no backup yet.
    pub fn new(text: &str) -> Timer {
        Timer { last: text.to_string(), seen: text.to_string(), ..Default::default() }
    }

    /// Whether a backup is due at `now`, the scene reading `snapshot`.
    pub fn tick(&mut self, snapshot: &str, now: f64, rendering: bool) -> bool {
        if now - self.checked_at < CHECK_SECS {
            return false;
        }
        self.checked_at = now;
        if snapshot != self.seen {
            self.seen = snapshot.to_string();
            self.changed_at = now;
        }
        if self.pending.as_ref().is_some_and(|(w, ..)| w.is_finished()) {
            self.reap();
        }
        if self.pending.is_some() || self.failed_at.is_some_and(|f| now - f < MAX_SECS) {
            return false;
        }
        due(self.seen != self.last, now - self.changed_at, now - self.written_at, rendering)
    }

    /// `writer` is writing a backup of the scene reading `snapshot`, started at `now`; it returns
    /// true once the file is in place.
    pub fn writing(&mut self, writer: JoinHandle<bool>, snapshot: &str, now: f64) {
        self.pending = Some((writer, snapshot.to_string(), now));
    }

    /// Waits for the write in progress, if any: before its file is removed, or the program ends.
    pub fn finish(&mut self) {
        if self.pending.is_some() {
            self.reap();
        }
    }

    /// Whether a write is in progress.
    #[cfg(test)]
    pub fn writing_now(&self) -> bool {
        self.pending.is_some()
    }

    /// The write that ended, on record: as the last backup, or as a failure to try again later.
    fn reap(&mut self) {
        let Some((writer, text, at)) = self.pending.take() else { return };
        if writer.join().unwrap_or(false) {
            self.last = text;
            self.written_at = at;
            self.failed_at = None;
        } else {
            self.failed_at = Some(at);
        }
    }

    /// The scene reading `snapshot` needs no backup (just saved, or just opened).
    pub fn clean(&mut self, snapshot: &str) {
        self.finish();
        self.last = snapshot.to_string();
        self.seen = snapshot.to_string();
    }
}

/// Writes `text` as this session's backup `path`: held first (its lock taken, so no other session
/// ever sees it unheld), then a temporary file of its own and a rename, so a crash never leaves a
/// half-written backup. The path is kept for the crash window.
pub fn write_file(path: &Path, text: &str) -> std::io::Result<()> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    if let Err(e) = hold(path) {
        adam_core::session_log::line("backup", &format!("{}: not locked ({e}); written all the same", path.display()));
    }
    let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let tmp = path.with_file_name(format!("{name}.tmp-{}-{}", std::process::id(), TMP_SEQ.fetch_add(1, Ordering::Relaxed)));
    if let Err(e) = std::fs::write(&tmp, text).and_then(|_| adam_core::platform::rename_replacing(&tmp, path)) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Ok(mut b) = LAST_WRITTEN.lock() {
        *b = Some(path.to_path_buf());
    }
    Ok(())
}

/// Removes the backup `path` (this session's, or one of a session that is gone) with its lock
/// file: the scene was saved, left or quit properly, or the user gave the backup up. A missing
/// file is fine. (A write of it in progress is waited for first: `Timer::finish`, which
/// `App::backup_leave` does.)
pub fn remove(path: &Path) {
    let _ = std::fs::remove_file(path);
    release(path);
    let _ = std::fs::remove_file(lock_path(path));
    let _ = std::fs::remove_file(old_owner_path(path));
    if let Ok(mut b) = LAST_WRITTEN.lock() {
        if b.as_deref().is_some_and(|p| same_file(p, path)) {
            *b = None;
        }
    }
}

fn same_file(a: &Path, b: &Path) -> bool {
    adam_core::platform::path_key(&a.to_string_lossy()) == adam_core::platform::path_key(&b.to_string_lossy())
}

/// The modification time of `backup` when it exists and is newer than the scene file `scene`:
/// changes the scene's file does not have.
pub fn newer_than(backup: &Path, scene: &Path) -> Option<SystemTime> {
    let b = std::fs::metadata(backup).ok()?.modified().ok()?;
    let s = std::fs::metadata(scene).ok()?.modified().ok()?;
    (b > s).then_some(b)
}

/// `t` as the machine's local date and time, "2026-10-25 14:03".
pub fn stamp(t: SystemTime) -> String {
    let l = adam_core::session_log::local_time_of(t);
    format!("{:04}-{:02}-{:02} {:02}:{:02}", l.year, l.month, l.day, l.hour, l.minute)
}

/// Whether `backup`, beside `scene`, is named like an earlier version's single backup
/// (`<stem>.backup.<ext>`): no earlier version marked its backups, so it may as well be the user's
/// own file, and is never deleted or moved away (`discard`, `adopt`).
fn unmarked(scene: &Path, backup: &Path) -> bool {
    let name = backup.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    scene_backup_owner(&scene_stem(scene), &name) == Some(None)
}

/// `backup` renamed to the first free `<stem>.backup.discarded[-N].<ext>` beside it, a name no
/// offer reads: an unmarked backup given up, kept for a look by hand.
fn set_aside(backup: &Path) -> std::io::Result<PathBuf> {
    let name = backup.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let stem = backup_stem(&name).unwrap_or(&name);
    let ext = scene::copy_extension(backup);
    let to = (1..1000)
        .map(|n| backup.with_file_name(if n == 1 { format!("{stem}.discarded.{ext}") } else { format!("{stem}.discarded-{n}.{ext}") }))
        .find(|p| std::fs::symlink_metadata(p).is_err())
        .ok_or_else(|| std::io::Error::other("no free name to set it aside"))?;
    std::fs::rename(backup, &to)?;
    Ok(to)
}

/// The backup of `o` given up by the user: removed (unless a session took it up since the
/// question). One named like an earlier version's backup beside a scene is set aside instead
/// (`unmarked`), never deleted: returns its new place.
pub fn discard(o: &Offer) -> Option<PathBuf> {
    let backup = o.backup();
    if held(backup) {
        adam_core::session_log::line("backup", &format!("{}: held by a running session now, kept", backup.display()));
        return None;
    }
    if let Offer::Scene { scene, .. } = o {
        if unmarked(scene, backup) {
            return match set_aside(backup) {
                Ok(to) => {
                    adam_core::session_log::line("backup", &format!("{} set aside as {}", backup.display(), to.display()));
                    Some(to)
                }
                Err(e) => {
                    adam_core::session_log::line("backup", &format!("{}: kept ({e})", backup.display()));
                    None
                }
            };
        }
    }
    adam_core::session_log::line("backup", &format!("discarded {}", backup.display()));
    remove(backup);
    None
}

/// A backup where none should be: the question for the user.
#[derive(Clone, Debug)]
pub enum Offer {
    /// The untitled scene of a Gear Comp that did not end properly.
    Untitled { backup: PathBuf, at: SystemTime },
    /// A scene's backup newer than its file. `loaded`: the file is already open (the scene given
    /// at startup), so declining only removes the backup.
    Scene { scene: PathBuf, backup: PathBuf, at: SystemTime, scene_at: SystemTime, loaded: bool },
}

impl Offer {
    fn backup(&self) -> &Path {
        match self {
            Offer::Untitled { backup, .. } | Offer::Scene { backup, .. } => backup,
        }
    }
}

/// The untitled backups in `dir` that no running session holds, in name order: a session's whose
/// lock is free (`held`), an earlier version's whose process no longer runs (`alive`), the single
/// file of the first versions. A process number reused by another program keeps an earlier
/// version's backup unoffered until that program ends: rare, and nothing is lost meanwhile.
pub fn orphan_untitled(dir: &Path, alive: impl Fn(u32) -> bool) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| match untitled_owner(&e.file_name().to_string_lossy()) {
            Some(UntitledOwner::Session(_)) => !held(&e.path()),
            Some(UntitledOwner::Process(pid)) => !alive(pid),
            Some(UntitledOwner::Nobody) => true,
            None => false,
        })
        .map(|e| e.path())
        .collect();
    v.sort();
    v
}

/// The untitled backups no running session holds, one offer each.
pub fn offers_untitled() -> Vec<Offer> {
    orphan_untitled(&untitled_dir(), adam_core::platform::process_alive)
        .into_iter()
        .filter_map(|backup| {
            let at = std::fs::metadata(&backup).ok()?.modified().ok()?;
            Some(Offer::Untitled { backup, at })
        })
        .collect()
}

/// The backups of `scene` beside it, every session's (this one's included), with their session
/// (None: an earlier version's single backup).
fn scene_backups(scene: &Path) -> Vec<(PathBuf, Option<String>)> {
    let (Some(dir), stem) = (scene.parent(), scene_stem(scene)) else { return Vec::new() };
    let dir = if dir.as_os_str().is_empty() { Path::new(".") } else { dir };
    let ext = scene.extension().filter(|_| scene::is_scene(scene));
    let mut v: Vec<(PathBuf, Option<String>)> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        // A graph sidecar can have backups from either format. Named scenes have their own.
        .filter(|e| ext.is_none_or(|ext| e.path().extension().is_some_and(|x| x.eq_ignore_ascii_case(ext))))
        .filter_map(|e| scene_backup_owner(&stem, &e.file_name().to_string_lossy()).map(|s| (scene.with_file_name(e.file_name()), s)))
        .collect();
    v.sort();
    v
}

/// The newest backup of `scene` newer than its file (`loaded`: the file is already open) that no
/// running session holds: not this session's own (the scene reopened and its changes given up),
/// not another instance's or another artist's over a share, whose work in progress it is. (Other
/// such backups, older, are offered in turn the next times the scene is opened.)
pub fn offer_for_scene(scene: &Path, loaded: bool) -> Option<Offer> {
    let scene_at = std::fs::metadata(scene).ok()?.modified().ok()?;
    let (backup, at) = scene_backups(scene)
        .into_iter()
        .filter_map(|(b, _)| newer_than(&b, scene).map(|at| (b, at)))
        .filter(|(b, _)| {
            let live = held(b);
            if live {
                adam_core::session_log::line("backup", &format!("{}: held by a running session, not offered", b.display()));
            }
            !live
        })
        .max_by_key(|(_, at)| *at)?;
    Some(Offer::Scene { scene: scene.to_path_buf(), backup, at, scene_at, loaded })
}

/// Another running session working on `scene` (its backup held), as "process N on MACHINE".
pub fn held_elsewhere(scene: &Path) -> Option<String> {
    let mine = path_for(Some(scene));
    scene_backups(scene).into_iter().find(|(b, s)| s.is_some() && !same_file(b, &mine) && held(b)).and_then(|(_, s)| s.map(|s| session_label(&s)))
}

/// Whether a backup of `scene` was written by a session of this machine (its file name's session
/// starts with this machine's name): a Gear Comp of this computer that did not close properly,
/// as opposed to another artist's over a share (or an earlier version's, which names no session).
fn from_this_machine(scene: &Path, backup: &Path) -> bool {
    let name = backup.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    match scene_backup_owner(&scene_stem(scene), &name) {
        Some(Some(s)) => s.rsplitn(3, '-').nth(2) == session().rsplitn(3, '-').nth(2),
        _ => false,
    }
}

/// A scene opened from its backup (opening.rs): the backup's time for the message, the backup
/// itself (kept until the scene is saved), and whether the scene has no file of its own.
pub struct Restore {
    pub stamp: String,
    pub backup: PathBuf,
    pub untitled: bool,
}

impl App {
    /// Each frame: the backup, when due. The text is the scene's file text (unknown nodes kept),
    /// written in the background: a slow network share must not hold the frame.
    pub(crate) fn backup_tick(&mut self, now: f64) {
        // the scenes of the other tabs (an agent may change them)
        if self.scenes.len() > 1 {
            self.backup_tick_stored(now, false);
        }
        // an empty graph has nothing worth keeping
        if self.engine.graph.ids().next().is_none() || !self.backup.tick(&self.snapshot, now, self.render_run.is_some()) {
            return;
        }
        let Ok(text) = self.engine.graph.file_text() else { return };
        let path = self.backup_path();
        let writer = std::thread::spawn(move || match write_file(&path, &text) {
            Ok(()) => true,
            Err(e) => {
                adam_core::session_log::line("backup", &format!("{}: {e}", path.display()));
                false
            }
        });
        self.backup.writing(writer, &self.snapshot, now);
    }

    /// The scene is left properly (saved, replaced after the save question, quit): its backup
    /// goes, once a write of it in progress has ended, so that one found later means Gear Comp
    /// did not close properly.
    pub(crate) fn backup_leave(&mut self) {
        self.backup.finish();
        remove(&self.backup_path());
    }

    /// This session's backup of the active scene (its tab's: `path_for_slot`).
    pub(crate) fn backup_path(&self) -> PathBuf {
        path_for_slot(self.graph_path.as_deref(), self.scenes.active_id())
    }

    /// The scene being left for the graph of `restore` (if any): its backup goes too, unless it is
    /// the very backup being restored, which stays until the scene is saved.
    pub(crate) fn backup_leave_for(&mut self, restore: Option<&Restore>) {
        self.backup.finish();
        let leaving = self.backup_path();
        if !restore.is_some_and(|r| same_file(&r.backup, &leaving)) {
            remove(&leaving);
        }
    }

    /// Startup, `scene` being the file given on the command line: the backups left behind, the
    /// given scene's first, then the untitled ones of Adams that no longer run.
    pub(crate) fn backup_offers_at_start(&mut self, scene: Option<&Path>) {
        self.backup_offers.extend(scene.and_then(|s| offer_for_scene(s, true)));
        self.backup_offers.extend(offers_untitled());
    }

    /// The question for the first backup found, and what its answer does. Restoring over a scene
    /// with unsaved changes (one just restored, say) goes through the save question first, like
    /// opening any scene would: the changes are saved or given up knowingly, never lost.
    pub(crate) fn backup_dialog(&mut self, ctx: &egui::Context) {
        if self.opening.is_some() || self.dialogs.confirm.is_some() {
            return;
        }
        let Some(o) = self.backup_offers.first() else { return };
        let mut choice = None;
        egui::Modal::new(egui::Id::new("backup")).show(ctx, |ui| {
            ui.set_width(440.0);
            // a crash of this computer's Gear Comp is said so; another artist's backup over a
            // share (or an earlier version's) is just a newer backup
            let own = match o {
                Offer::Untitled { .. } => true,
                Offer::Scene { scene, backup, .. } => from_this_machine(scene, backup),
            };
            ui.heading(t(if own { "Gear Comp did not close properly" } else { "A newer backup of this scene was found" }));
            ui.add_space(6.0);
            let (text, yes, no) = match o {
                Offer::Untitled { at, .. } => (fill(t("Restore the unsaved scene from {}?"), &[&stamp(*at)]), "Restore", "Delete backup"),
                Offer::Scene { scene, at, scene_at, .. } => {
                    let name = scene.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                    (
                        fill(t("A backup of {} from {} is newer than the saved file ({}). Restore it?"), &[&name, &stamp(*at), &stamp(*scene_at)]),
                        "Restore backup",
                        "Open saved file",
                    )
                }
            };
            ui.add(egui::Label::new(text).wrap());
            ui.add_space(16.0);
            // laid out from the right: the secondary answer at the right edge, the restore (main) left of it
            ui.horizontal(|ui| {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if crate::guide_ui::dialog_button(ui, no, false) {
                        choice = Some(false);
                    }
                    if crate::guide_ui::dialog_button(ui, yes, true) {
                        choice = Some(true);
                    }
                });
            });
            ui.add_space(4.0);
        });
        if let Some(restore) = choice {
            let o = self.backup_offers.remove(0);
            if restore {
                self.ask(crate::menus::Pending::Restore(o), ctx);
            } else {
                self.backup_discard(o);
            }
        }
    }

    /// The backup's graph in place of the scene (the loading screen of an opening), the scene
    /// keeping its own path: the restored changes are unsaved until the user saves them. An
    /// untitled backup becomes this Gear Comp's; the other untitled ones wait for another Gear Comp or the
    /// next start, since restoring them would replace the scene just restored.
    pub(crate) fn backup_restore(&mut self, o: Offer) {
        let (backup, at, scene, loaded) = match o {
            Offer::Untitled { backup, at } => (backup, at, None, true),
            Offer::Scene { backup, at, scene, loaded, .. } => (backup, at, Some(scene), loaded),
        };
        match adam_engine::Graph::load(&backup) {
            Ok(g) => {
                let over = scene.as_ref().map(|s| s.display().to_string()).unwrap_or_else(|| "the untitled scene".into());
                adam_core::session_log::line("backup", &format!("restored {} over {over}", backup.display()));
                // the backup becomes this session's: held, so no other session offers it while the
                // restored changes wait to be saved, and removed at this session's proper end
                let backup = adopt_in(&backup, scene.as_deref(), self.scenes.active_id());
                // the other untitled backups: each into a tab of its own when scenes open in
                // tabs, otherwise they wait (restoring one would replace the scene just restored)
                if scene.is_none() && !self.prefs.open_in_tab {
                    self.backup_offers.retain(|o| !matches!(o, Offer::Untitled { .. }));
                }

                let restore = Restore { stamp: stamp(at), backup: backup.clone(), untitled: scene.is_none() };
                self.open_graph(scene.unwrap_or(backup), g, Some(restore));
            }
            Err(e) => {
                self.message = fill(t("The backup {} cannot be read: {}"), &[&backup.display(), &e]);
                adam_core::session_log::line("backup", &format!("unreadable backup {}: {e}", backup.display()));
                // the saved scene then; the backup stays for a look by hand
                if let (Some(s), false) = (scene, loaded) {
                    self.open_scene_file(s);
                }
            }
        }
    }

    /// The backup goes (unless a session took it up since the question); the saved scene opens
    /// when it is not open yet.
    fn backup_discard(&mut self, o: Offer) {
        if let Some(to) = discard(&o) {
            let name = |p: &Path| p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
            self.message = fill(t("{} was kept, renamed {}."), &[&name(o.backup()), &name(&to)]);
        }
        if let Offer::Scene { scene, loaded: false, .. } = o {
            self.open_scene_file(scene);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, UNIX_EPOCH};

    /// A write that ends at once, well or not, on the timer's record.
    fn wrote(t: &mut Timer, snapshot: &str, now: f64, ok: bool) {
        t.writing(std::thread::spawn(move || ok), snapshot, now);
        t.finish();
    }

    /// A backup follows a change after a quiet moment, or a minute after the previous one; never
    /// without a change, never during a render.
    #[test]
    fn when_to_write() {
        assert!(!due(false, 100.0, 100.0, false));
        assert!(!due(true, 1.0, 10.0, false));
        assert!(due(true, 5.0, 10.0, false));
        assert!(due(true, 1.0, 60.0, false));
        assert!(!due(true, 5.0, 60.0, true));
    }

    /// The timer compares once a second and counts the quiet time from the last change it saw.
    #[test]
    fn timer() {
        let mut t = Timer::new("a");
        assert!(!t.tick("a", 1.0, false));
        assert!(!t.tick("b", 2.0, false)); // just changed
        assert!(!t.tick("b", 2.5, false)); // not compared again within the second
        assert!(!t.tick("b", 6.0, false)); // 4 s of quiet
        assert!(t.tick("b", 7.0, false)); // 5 s
        wrote(&mut t, "b", 7.0, true);
        assert!(!t.tick("b", 13.0, false), "backed up already");
        // editing without a pause: a backup a minute after the previous one
        for s in 8..67 {
            assert!(!t.tick(&format!("c{s}"), s as f64, false), "{s}");
        }
        assert!(t.tick("c67", 67.0, false));
        wrote(&mut t, "c67", 67.0, true);
        // a render holds the backup; it comes right after
        assert!(!t.tick("d", 68.0, false));
        assert!(!t.tick("d", 74.0, true));
        assert!(t.tick("d", 75.0, false));
        wrote(&mut t, "d", 75.0, true);
        // saved: nothing to back up until the next change, which (the last backup being a minute
        // old) is kept at once
        t.clean("d");
        assert!(!t.tick("d", 200.0, false));
        assert!(t.tick("e", 201.0, false));
        // a failed write is not on record: tried again, after a pause
        wrote(&mut t, "e", 201.0, false);
        assert!(!t.tick("e", 210.0, false));
        assert!(t.tick("e", 262.0, false));
        wrote(&mut t, "e", 262.0, true);
        assert!(!t.tick("e", 300.0, false));
    }

    /// Tests that write backups one at a time: they share the session's lock table and
    /// `LAST_WRITTEN`.
    static FILES: Mutex<()> = Mutex::new(());

    fn files() -> std::sync::MutexGuard<'static, ()> {
        FILES.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("adam_backup_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn names(v: &[PathBuf]) -> Vec<String> {
        v.iter().map(|p| p.file_name().unwrap().to_string_lossy().to_string()).collect()
    }

    /// Each session's backup goes beside the scene under the scene's name and the session's, or in
    /// the data folder for an untitled scene; the names of earlier versions are still recognised.
    #[test]
    fn backup_path() {
        let s = session();
        assert!(is_session(s), "{s}");
        assert!(s.contains(&format!("-{}-", std::process::id())));
        assert_eq!(path_for(Some(Path::new("D:/shots/sh010_v003.adam"))), PathBuf::from(format!("D:/shots/sh010_v003.backup.{s}.adam")));
        assert_eq!(path_for(None), untitled_dir().join(format!("sans_titre-{s}.backup.gcomp")));
        assert!(path_for(None).starts_with(adam_core::platform::data_dir()));
        assert_eq!(scene_backup_owner("sh010", &format!("sh010.backup.{s}.adam")), Some(Some(s.to_string())));
        assert_eq!(scene_backup_owner("sh010", "sh010.backup.adam"), Some(None));
        for other in ["sh010.adam", "sh010_v2.backup.adam", "sh010.backup.adam.lock", "sh010.backup.x.adam", "sh010.backup.H-1-2.adam.tmp-1-0"] {
            assert_eq!(scene_backup_owner("sh010", other), None, "{other}");
        }
        assert_eq!(untitled_owner(&format!("sans_titre-{s}.backup.adam")), Some(UntitledOwner::Session(s.to_string())));
        assert_eq!(untitled_owner("sans_titre-4242.backup.adam"), Some(UntitledOwner::Process(4242)));
        assert_eq!(untitled_owner("sans_titre.backup.adam"), Some(UntitledOwner::Nobody));
        for other in ["sans_titre-x.backup.adam", "sans_titre-.backup.adam", "sans_titre-12.adam", "shot.backup.adam", "sans_titre-12.backup.adam.tmp-1-0"] {
            assert_eq!(untitled_owner(other), None, "{other}");
        }
        assert_eq!(session_label("GEAR-WS12-4242-1793011200"), "process 4242 on GEAR-WS12");
    }

    /// A write still running holds the next one, and is waited for before the file goes (what
    /// `backup_leave` does): the removal never leaves a backup written after it.
    #[test]
    fn a_pending_write_ends_before_the_backup_goes() {
        let _f = files();
        let d = scratch("pending");
        let path = d.join(format!("slow.backup.{}.adam", session()));
        let mut t = Timer::new("a");
        let p = path.clone();
        t.writing(
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(300));
                write_file(&p, "late").is_ok()
            }),
            "b",
            1.0,
        );
        assert!(t.writing_now() && !t.tick("b", 2.5, false));
        t.finish();
        assert!(!t.writing_now() && path.exists(), "the write ended before finish returned");
        remove(&path);
        assert!(!path.exists() && !lock_path(&path).exists());
        assert!(!t.tick("b", 10.0, false), "b is on record as written");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// At startup, the untitled backups offered are those whose session is gone (lock free), those
    /// of earlier versions whose process no longer runs, and the single file of the first versions;
    /// the held ones are left alone.
    #[test]
    fn orphans_among_the_untitled_backups() {
        let _f = files();
        let d = scratch("orphans");
        let gone = d.join("sans_titre-OTHER-7-100.backup.adam");
        let mine = d.join(format!("sans_titre-{}.backup.adam", session()));
        for n in ["sans_titre-100.backup.adam", "sans_titre-200.backup.adam", "sans_titre.backup.adam", "notes.txt", "sans_titre-300.backup.adam.tmp-300-0"] {
            std::fs::write(d.join(n), "x").unwrap();
        }
        std::fs::write(&gone, "x").unwrap();
        std::fs::write(lock_path(&gone), "").unwrap(); // its lock file, nobody holding it: a crash
        write_file(&mine, "x").unwrap();
        assert_eq!(
            names(&orphan_untitled(&d, |pid| pid == 100)),
            ["sans_titre-200.backup.adam", "sans_titre-OTHER-7-100.backup.adam", "sans_titre.backup.adam"]
        );
        assert_eq!(names(&orphan_untitled(&d, |_| true)), ["sans_titre-OTHER-7-100.backup.adam", "sans_titre.backup.adam"]);
        assert!(orphan_untitled(&d.join("absent"), |_| false).is_empty());
        remove(&mine);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Each tab's untitled scene has a backup of its own, still read as this session's (held, so
    /// never offered while it runs; offered after a crash); a scene with a file keeps its one name.
    #[test]
    fn each_tab_has_its_own_untitled_backup() {
        let _f = files();
        let s = session();
        assert_eq!(path_for_slot(None, 0), path_for(None));
        let second = path_for_slot(None, 2);
        assert_eq!(second, untitled_dir().join(format!("sans_titre-{s}-2.backup.gcomp")));
        assert_ne!(second, path_for_slot(None, 3));
        let scene = Path::new("D:/shots/sh010_v003.adam");
        assert_eq!(path_for_slot(Some(scene), 5), path_for(Some(scene)));
        let name = second.file_name().unwrap().to_string_lossy().to_string();
        assert!(matches!(untitled_owner(&name), Some(UntitledOwner::Session(_))), "{name}");
        // in a folder: held while this session runs, an orphan once its lock is free
        let d = scratch("slots");
        let mine = d.join(&name);
        write_file(&mine, "x").unwrap();
        assert!(orphan_untitled(&d, |_| false).is_empty(), "held by this session");
        release(&mine);
        assert_eq!(names(&orphan_untitled(&d, |_| false)), [name.clone()]);
        remove(&mine);
        let _ = std::fs::remove_dir_all(&d);
    }

    fn set_mtime(p: &Path, t: SystemTime) {

        std::fs::File::options().write(true).open(p).unwrap().set_modified(t).unwrap();
    }

    #[test]
    fn same_stem_scenes_have_separate_backups_and_locks() {
        let _f = files();
        let d = scratch("endings");
        let shots = [d.join("shot.adam"), d.join("shot.GcOmP")];
        let copies = shots.each_ref().map(|p| path_for(Some(p)));
        assert_ne!(lock_path(&copies[0]), lock_path(&copies[1]));
        for (shot, copy) in shots.iter().zip(&copies) {
            assert_eq!(copy.extension(), shot.extension());
            std::fs::write(shot, "saved").unwrap();
            write_file(copy, "changed").unwrap();
            set_mtime(copy, SystemTime::now() + Duration::from_secs(60));
            assert!(held(copy));
        }
        release(&copies[0]);
        assert!(offer_for_scene(&shots[1], false).is_none());
        release(&copies[1]);
        for (shot, copy) in shots.iter().zip(&copies) {
            assert_eq!(offer_for_scene(shot, false).unwrap().backup(), copy);
            remove(copy);
        }
        for name in ["shot.backup.ADAM", "shot.backup.gcomp"] {
            std::fs::write(d.join(name), "old").unwrap();
        }
        assert_eq!(scene_backups(&shots[0]), [(d.join("shot.backup.ADAM"), None)]);
        assert_eq!(scene_backups(&shots[1]), [(d.join("shot.backup.gcomp"), None)]);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A backup counts when it exists and is newer than the scene's file.
    #[test]
    fn newer_backup() {
        let _f = files();
        let d = scratch("newer");
        let scene = d.join("s.adam");
        let backup = path_for(Some(&scene));
        std::fs::write(&scene, "x").unwrap();
        assert!(newer_than(&backup, &scene).is_none(), "no backup");
        write_file(&backup, "y").unwrap();
        assert_eq!(last_written().as_deref(), Some(backup.as_path()));
        assert_eq!(std::fs::read_dir(&d).unwrap().count(), 3, "the scene, the backup and its lock file; no temporary file left");
        let t0 = std::fs::metadata(&scene).unwrap().modified().unwrap();
        set_mtime(&backup, t0 + Duration::from_secs(10));
        assert_eq!(newer_than(&backup, &scene), Some(t0 + Duration::from_secs(10)));
        set_mtime(&backup, t0 - Duration::from_secs(10));
        assert!(newer_than(&backup, &scene).is_none(), "older backup");
        assert!(newer_than(&backup, &d.join("absent.adam")).is_none(), "no scene");
        remove(&backup);
        assert!(!backup.exists() && !lock_path(&backup).exists() && last_written().is_none());
        remove(&backup); // twice is fine
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The label of a time: date and minutes, in the machine's zone (a day later reads a day later;
    /// mid-January, no zone changes its clock in between).
    #[test]
    fn time_label() {
        let t = UNIX_EPOCH + Duration::from_secs(10971 * 86400 + 12 * 3600); // 2000-01-15 12:00 UTC
        let (a, b) = (stamp(t), stamp(t + Duration::from_secs(86400)));
        assert_eq!(a.len(), 16, "{a}");
        assert!(a.starts_with("2000-01-1") && b.starts_with("2000-01-1"), "{a} {b}");
        assert_eq!(&a[11..], &b[11..], "{a} {b}");
        assert_eq!(b[8..10].parse::<u32>().unwrap(), a[8..10].parse::<u32>().unwrap() + 1, "{a} {b}");
    }

    /// Two sessions on one scene: each writes and removes only its own backup; a backup whose lock
    /// another session holds is its work in progress (never offered, never removed), and once that
    /// session is gone (lock released) it is offered, the newest first. (Another session is played
    /// by a second lock on the file, as a second process would take it.)
    #[test]
    fn sessions_never_touch_each_others_backups() {
        let _f = files();
        let d = scratch("sessions");
        let scene = d.join("sh010.adam");
        std::fs::write(&scene, "scene").unwrap();
        let t0 = std::fs::metadata(&scene).unwrap().modified().unwrap();
        // artist 1, another session, editing: its backup and its lock, held
        let other = d.join("sh010.backup.OTHER-4242-1700000000.adam");
        std::fs::write(&other, "artist 1").unwrap();
        set_mtime(&other, t0 + Duration::from_secs(30));
        let other_lock = File::options().read(true).write(true).create(true).truncate(false).open(lock_path(&other)).unwrap();
        other_lock.try_lock().unwrap();
        assert!(held(&other));
        assert!(offer_for_scene(&scene, false).is_none(), "work in progress of a running session");
        assert_eq!(held_elsewhere(&scene).as_deref(), Some("process 4242 on OTHER"));
        // artist 2, this session, opens the scene, edits, then leaves it: only its own backup goes
        let mine = path_for(Some(&scene));
        write_file(&mine, "artist 2").unwrap();
        set_mtime(&mine, t0 + Duration::from_secs(20));
        assert!(held(&mine));
        assert!(offer_for_scene(&scene, false).is_none(), "its own backup is no crash either");
        remove(&mine);
        assert!(other.exists() && lock_path(&other).exists(), "the other session's backup is untouched");
        // a discard of an offer taken meanwhile by a running session keeps it
        assert!(held(&other));
        // artist 1 crashes: the lock is released, the backup is offered
        drop(other_lock);
        // a child process another test spawns at this moment can hold a copy of the lock until
        // it starts its program: wait for it rather than fail
        let t = std::time::Instant::now();
        while held(&other) && t.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(!held(&other));
        assert!(held_elsewhere(&scene).is_none());
        match offer_for_scene(&scene, false) {
            Some(Offer::Scene { backup, loaded: false, .. }) => assert_eq!(backup, other),
            o => panic!("{o:?}"),
        }
        // an older crashed backup and an earlier version's one: the newest is offered first
        let legacy = d.join("sh010.backup.adam");
        std::fs::write(&legacy, "old").unwrap();
        set_mtime(&legacy, t0 + Duration::from_secs(10));
        assert!(matches!(offer_for_scene(&scene, false), Some(Offer::Scene { backup, .. }) if backup == other));
        // restored: it becomes this session's, held, its old lock file gone
        let adopted = adopt(&other, Some(&scene));
        assert_eq!(adopted, mine);
        assert!(held(&mine) && !other.exists() && !lock_path(&other).exists());
        assert!(matches!(offer_for_scene(&scene, false), Some(Offer::Scene { backup, .. }) if backup == legacy), "the restored one is this session's now");
        remove(&mine);
        remove(&legacy);
        assert!(offer_for_scene(&scene, false).is_none());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A file named like an earlier version's backup beside the scene (`sh010.backup.adam`) may be
    /// the user's own copy: no earlier version marked its backups. Offered when newer, it is never
    /// deleted: given up ("Open saved file"), it is set aside under a name no offer reads; restored,
    /// it is copied, not moved. This session's own backups still go as before.
    #[test]
    fn a_file_named_like_an_old_backup_is_never_deleted() {
        let _f = files();
        let d = scratch("legacy");
        let scene = d.join("sh010.adam");
        std::fs::write(&scene, "scene").unwrap();
        let t0 = std::fs::metadata(&scene).unwrap().modified().unwrap();
        let own = d.join("sh010.backup.adam");
        std::fs::write(&own, "the user's own copy").unwrap();
        set_mtime(&own, t0 + Duration::from_secs(30));
        let backup = match offer_for_scene(&scene, false) {
            Some(Offer::Scene { backup, .. }) => backup,
            o => panic!("{o:?}"),
        };
        assert_eq!(backup, own);
        let o = offer_for_scene(&scene, false).unwrap();
        assert!(discard(&o).is_some_and(|to| to.exists()));
        let left: Vec<String> = std::fs::read_dir(&d).unwrap().flatten().map(|e| e.file_name().to_string_lossy().to_string()).collect();
        let kept = left
            .iter()
            .filter(|n| n.as_str() != "sh010.adam")
            .map(|n| d.join(n))
            .find(|p| std::fs::read(p).ok().as_deref() == Some(&b"the user's own copy"[..]));
        assert!(kept.is_some(), "the file is kept, under some name: {left:?}");
        assert!(offer_for_scene(&scene, false).is_none(), "and not offered again: {left:?}");
        // set aside twice: the first one kept is not overwritten
        std::fs::write(&own, "a second copy").unwrap();
        set_mtime(&own, t0 + Duration::from_secs(40));
        discard(&offer_for_scene(&scene, false).unwrap());
        let contents: Vec<Vec<u8>> = std::fs::read_dir(&d).unwrap().flatten().filter_map(|e| std::fs::read(e.path()).ok()).collect();
        assert!(contents.iter().any(|c| c == b"the user's own copy") && contents.iter().any(|c| c == b"a second copy"));
        // restored: the file stays where it is, and this session's copy of it is removed at its end
        std::fs::write(&own, "a third copy").unwrap();
        set_mtime(&own, t0 + Duration::from_secs(50));
        let adopted = adopt(&own, Some(&scene));
        assert_eq!(adopted, path_for(Some(&scene)));
        assert_eq!(std::fs::read(&own).unwrap(), b"a third copy");
        assert_eq!(std::fs::read(&adopted).unwrap(), b"a third copy");
        remove(&adopted);
        assert!(own.exists() && !adopted.exists());
        // a session's backup (named so) is still removed when given up
        let mine = path_for(Some(&scene));
        write_file(&mine, "mine").unwrap();
        release(&mine);
        let o = Offer::Scene { scene: scene.clone(), backup: mine.clone(), at: t0, scene_at: t0, loaded: true };
        assert!(discard(&o).is_none());
        assert!(!mine.exists() && !lock_path(&mine).exists());
        let _ = std::fs::remove_dir_all(&d);
    }
}
