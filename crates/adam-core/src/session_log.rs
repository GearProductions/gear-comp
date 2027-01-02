//! Session log: one text file per day, `<data_dir>/logs/gear-comp-YYYY-MM-DD.log`, that keeps what
//! happened in Gear Comp (startup, status-bar messages, file errors, renders, crash reports) for
//! support after the fact. The last `KEEP_DAYS` days are kept; older files are removed when the
//! log opens.
//!
//! Nothing is written until `init` is called (the application does, the command-line renderer
//! and the tests do not). Writing never panics: an unwritable disk only loses lines.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Days of logs kept, today included.
pub const KEEP_DAYS: i64 = 14;

/// Folder of the logs.
pub fn log_dir() -> PathBuf {
    crate::platform::data_dir().join("logs")
}

struct Sink {
    dir: PathBuf,
    /// Day of the open file ("YYYY-MM-DD").
    day: String,
    file: Option<std::io::BufWriter<std::fs::File>>,
    /// After a failed open, the next attempt (an unwritable disk is not retried on every line).
    retry_at: Option<Instant>,
}

static SINK: Mutex<Option<Sink>> = Mutex::new(None);

fn sink() -> MutexGuard<'static, Option<Sink>> {
    SINK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Opens the log in `dir` (created if needed), after removing the files older than `KEEP_DAYS`
/// days. Returns the path of today's file (it may still be unwritable).
pub fn init(dir: &Path) -> PathBuf {
    let now = local_now();
    let _ = std::fs::create_dir_all(dir);
    prune(dir, &now, KEEP_DAYS);
    let day = now.date();
    let mut s = Sink { dir: dir.to_path_buf(), day: String::new(), file: None, retry_at: None };
    open_day(&mut s, &day);
    *sink() = Some(s);
    file_for(dir, &day)
}

/// Is the log open?
pub fn active() -> bool {
    sink().is_some()
}

fn file_for(dir: &Path, day: &str) -> PathBuf {
    dir.join(format!("gear-comp-{day}.log"))
}

fn open_day(s: &mut Sink, day: &str) {
    s.day = day.to_string();
    s.file = std::fs::OpenOptions::new().create(true).append(true).open(file_for(&s.dir, day)).ok().map(std::io::BufWriter::new);
    s.retry_at = if s.file.is_none() { Some(Instant::now() + Duration::from_secs(60)) } else { None };
}

fn write_to(s: &mut Sink, category: &str, msg: &str) {
    let now = local_now();
    let day = now.date();
    if day != s.day {
        // midnight passed: tomorrow's file (and the oldest one goes)
        let _ = s.file.as_mut().map(|f| f.flush());
        prune(&s.dir, &now, KEEP_DAYS);
        open_day(s, &day);
    } else if s.file.is_none() && s.retry_at.is_some_and(|t| Instant::now() >= t) {
        open_day(s, &day);
    }
    let Some(f) = s.file.as_mut() else { return };
    let ok = f.write_all(format_line(&now, category, msg).as_bytes()).and_then(|_| f.flush()).is_ok();
    if !ok {
        s.file = None;
        s.retry_at = Some(Instant::now() + Duration::from_secs(60));
    }
}

/// Appends one line (`category`: "start", "status", "source", "render", "crash"…). Safe from
/// any thread; nothing happens before `init`.
pub fn line(category: &str, msg: &str) {
    if let Some(s) = sink().as_mut() {
        write_to(s, category, msg);
    }
}

/// Like `line`, but gives up instead of waiting when another thread is writing: for the crash
/// and out-of-memory reports, which may run while the log itself is in use.
pub fn try_line(category: &str, msg: &str) {
    let mut g = match SINK.try_lock() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return,
    };
    if let Some(s) = g.as_mut() {
        write_to(s, category, msg);
    }
}

/// `2026-10-22 14:03:07.125 [render] message`; the following lines of a multi-line message are
/// indented under the first, so that each entry starts with its time.
pub fn format_line(t: &LocalTime, category: &str, msg: &str) -> String {
    let mut out = format!("{} {:02}:{:02}:{:02}.{:03} [{category}] ", t.date(), t.hour, t.minute, t.second, t.millis);
    let mut lines = msg.trim_end().lines();
    out.push_str(lines.next().unwrap_or(""));
    for l in lines {
        out.push_str("\n    ");
        out.push_str(l);
    }
    out.push('\n');
    out
}

/// Removes the `gear-comp-YYYY-MM-DD.log` files of `dir` older than `keep_days` days before `today`
/// (today counts as one). Other files are left alone. Returns the removed files.
pub fn prune(dir: &Path, today: &LocalTime, keep_days: i64) -> Vec<PathBuf> {
    let today = days_from_civil(today.year, today.month, today.day);
    let mut removed = Vec::new();
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        let Some((y, m, d)) = log_file_day(&name) else { continue };
        if today - days_from_civil(y, m, d) >= keep_days && std::fs::remove_file(e.path()).is_ok() {
            removed.push(e.path());
        }
    }
    removed
}

/// Day of a log file name (`gear-comp-2026-10-22.log`).
fn log_file_day(name: &str) -> Option<(i32, u32, u32)> {
    let d = name.strip_prefix("gear-comp-")?.strip_suffix(".log")?;
    let mut it = d.split('-');
    let (y, m, dd) = (it.next()?.parse().ok()?, it.next()?.parse().ok()?, it.next()?.parse().ok()?);
    (it.next().is_none() && (1..=12).contains(&m) && (1..=31).contains(&dd)).then_some((y, m, dd))
}

/// Days since 1970-01-01 of a calendar date (proleptic Gregorian).
pub fn days_from_civil(y: i32, m: u32, d: u32) -> i64 {
    let y = y as i64 - (m <= 2) as i64;
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m as i64 + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

/// Local date and time of the machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocalTime {
    pub year: i32,
    pub month: u32,
    pub day: u32,
    pub hour: u32,
    pub minute: u32,
    pub second: u32,
    pub millis: u32,
}

impl LocalTime {
    /// "YYYY-MM-DD".
    pub fn date(&self) -> String {
        format!("{:04}-{:02}-{:02}", self.year, self.month, self.day)
    }
}

/// The machine's local time now (UTC when the system cannot say).
pub fn local_now() -> LocalTime {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct SystemTime {
            year: u16,
            month: u16,
            day_of_week: u16,
            day: u16,
            hour: u16,
            minute: u16,
            second: u16,
            millis: u16,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetLocalTime(t: *mut SystemTime);
        }
        let mut t = SystemTime { year: 1970, month: 1, day_of_week: 0, day: 1, hour: 0, minute: 0, second: 0, millis: 0 };
        unsafe { GetLocalTime(&mut t) };
        LocalTime {
            year: t.year as i32,
            month: t.month as u32,
            day: t.day as u32,
            hour: t.hour as u32,
            minute: t.minute as u32,
            second: t.second as u32,
            millis: t.millis as u32,
        }
    }
    #[cfg(not(windows))]
    local_time_of(std::time::SystemTime::now())
}

/// A moment (a file's modification time, say) as the machine's local date and time, with the
/// zone's rules of that moment (summer time included), UTC when the system cannot say. Times
/// before 1970 read as 1970-01-01.
pub fn local_time_of(t: std::time::SystemTime) -> LocalTime {
    let since = t.duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    #[cfg(windows)]
    {
        #[repr(C)]
        struct SystemTime {
            year: u16,
            month: u16,
            day_of_week: u16,
            day: u16,
            hour: u16,
            minute: u16,
            second: u16,
            millis: u16,
        }
        #[repr(C)]
        struct FileTime {
            low: u32,
            high: u32,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn FileTimeToSystemTime(ft: *const FileTime, st: *mut SystemTime) -> i32;
            fn SystemTimeToTzSpecificLocalTime(zone: *const u8, utc: *const SystemTime, local: *mut SystemTime) -> i32;
        }
        // a file time counts 100 ns steps from 1601-01-01
        let ticks = since.as_nanos() / 100 + 116_444_736_000_000_000;
        let ft = FileTime { low: ticks as u32, high: (ticks >> 32) as u32 };
        let zero = || SystemTime { year: 1970, month: 1, day_of_week: 0, day: 1, hour: 0, minute: 0, second: 0, millis: 0 };
        let (mut u, mut l) = (zero(), zero());
        // the zone's rules at that date, not today's (FileTimeToLocalFileTime would apply today's)
        if unsafe { FileTimeToSystemTime(&ft, &mut u) } == 0 || unsafe { SystemTimeToTzSpecificLocalTime(std::ptr::null(), &u, &mut l) } == 0 {
            return utc(since);
        }
        LocalTime {
            year: l.year as i32,
            month: l.month as u32,
            day: l.day as u32,
            hour: l.hour as u32,
            minute: l.minute as u32,
            second: l.second as u32,
            millis: l.millis as u32,
        }
    }
    #[cfg(unix)]
    {
        let secs = since.as_secs() as libc::time_t;
        let mut tm: libc::tm = unsafe { std::mem::zeroed() };
        if unsafe { libc::localtime_r(&secs, &mut tm) }.is_null() {
            return utc(since);
        }
        LocalTime {
            year: tm.tm_year + 1900,
            month: (tm.tm_mon + 1) as u32,
            day: tm.tm_mday as u32,
            hour: tm.tm_hour as u32,
            minute: tm.tm_min as u32,
            second: tm.tm_sec as u32,
            millis: since.subsec_millis(),
        }
    }
    #[cfg(not(any(windows, unix)))]
    utc(since)
}

fn utc(since_epoch: Duration) -> LocalTime {
    let s = since_epoch.as_secs() as i64;
    let (days, rem) = (s.div_euclid(86400), s.rem_euclid(86400));
    // civil_from_days (Howard Hinnant)
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = (yoe + era * 400 + (m <= 2) as i64) as i32;
    LocalTime {
        year: y,
        month: m,
        day: d,
        hour: (rem / 3600) as u32,
        minute: (rem / 60 % 60) as u32,
        second: (rem % 60) as u32,
        millis: since_epoch.subsec_millis(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(year: i32, month: u32, day: u32) -> LocalTime {
        LocalTime { year, month, day, hour: 9, minute: 5, second: 3, millis: 7 }
    }

    #[test]
    fn line_format() {
        assert_eq!(format_line(&at(2026, 10, 2), "render", "Render: 3 frames"), "2026-10-02 09:05:03.007 [render] Render: 3 frames\n");
        // a multi-line message stays one entry; trailing newlines dropped
        assert_eq!(format_line(&at(2026, 1, 31), "crash", "stopped\nat main.rs\n"), "2026-01-31 09:05:03.007 [crash] stopped\n    at main.rs\n");
        assert_eq!(format_line(&at(2026, 1, 31), "status", ""), "2026-01-31 09:05:03.007 [status] \n");
    }

    #[test]
    fn calendar() {
        assert_eq!(days_from_civil(1970, 1, 1), 0);
        assert_eq!(days_from_civil(2000, 3, 1) - days_from_civil(2000, 2, 28), 2);
        assert_eq!(days_from_civil(2026, 3, 1) - days_from_civil(2026, 2, 28), 1);
        let t = utc(Duration::from_secs(days_from_civil(2026, 10, 22) as u64 * 86400 + 3661));
        assert_eq!((t.year, t.month, t.day, t.hour, t.minute, t.second), (2026, 10, 22, 1, 1, 1));
        let now = local_now();
        assert!((2020..2200).contains(&now.year) && (1..=12).contains(&now.month) && (1..=31).contains(&now.day), "{now:?}");
    }

    /// A past moment in local time: a day later reads the same clock time a day later (mid-January,
    /// no zone changes its clock in between); now reads as `local_now` does.
    #[test]
    fn a_moment_in_local_time() {
        let t = std::time::UNIX_EPOCH + Duration::from_secs(days_from_civil(2000, 1, 15) as u64 * 86400 + 12 * 3600);
        let (a, b) = (local_time_of(t), local_time_of(t + Duration::from_secs(86400)));
        assert_eq!((a.year, a.month, a.second, a.millis), (2000, 1, 0, 0), "{a:?}");
        assert_eq!((b.day, b.hour, b.minute), (a.day + 1, a.hour, a.minute), "{a:?} {b:?}");
        let (n, m) = (local_now(), local_time_of(std::time::SystemTime::now()));
        assert!(n.day != m.day || (n.hour * 60 + n.minute).abs_diff(m.hour * 60 + m.minute) <= 1, "{n:?} {m:?}");
        assert_eq!(local_time_of(std::time::UNIX_EPOCH - Duration::from_secs(5)).year, 1970);
    }

    #[test]
    fn pruning_keeps_the_last_days() {
        let dir = std::env::temp_dir().join(format!("adam_log_prune_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // today 2026-03-05: kept back to 2026-02-20 (14 days, today included)
        let names = [
            "gear-comp-2026-03-05.log",
            "gear-comp-2026-02-20.log",
            "gear-comp-2026-02-19.log",
            "gear-comp-2025-12-31.log",
            "notes.txt",
            "gear-comp-2026-13-01.log",
        ];
        for n in names {
            std::fs::write(dir.join(n), "x").unwrap();
        }
        let mut removed: Vec<String> =
            prune(&dir, &at(2026, 3, 5), 14).iter().map(|p| p.file_name().unwrap().to_string_lossy().to_string()).collect();
        removed.sort();
        assert_eq!(removed, ["gear-comp-2025-12-31.log", "gear-comp-2026-02-19.log"]);
        for kept in ["gear-comp-2026-03-05.log", "gear-comp-2026-02-20.log", "notes.txt", "gear-comp-2026-13-01.log"] {
            assert!(dir.join(kept).exists(), "{kept}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn writes_after_init_only() {
        // before init: nothing, no panic
        line("test", "lost");
        let dir = std::env::temp_dir().join(format!("adam_log_write_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let file = init(&dir);
        assert!(active());
        line("status", "first");
        try_line("crash", "second\ndetail");
        let text = std::fs::read_to_string(&file).unwrap();
        assert!(text.contains("[status] first\n") && text.contains("[crash] second\n    detail\n"), "{text}");
        assert!(!text.contains("lost"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
