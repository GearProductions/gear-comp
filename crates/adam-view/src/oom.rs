//! Out of memory: Rust stops the program without going through the crash report.
//! Gear Comp's allocator first records the refused size, the memory state and the call
//! stack in `%LOCALAPPDATA%\GearComp\crash.txt`, then warns (error window).

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, Ordering};

pub struct Alloc;

static REPORTED: AtomicBool = AtomicBool::new(false);

unsafe impl GlobalAlloc for Alloc {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if p.is_null() {
            refused(l.size());
        }
        p
    }

    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(l) };
        if p.is_null() {
            refused(l.size());
        }
        p
    }

    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }

    unsafe fn realloc(&self, p: *mut u8, l: Layout, size: usize) -> *mut u8 {
        let q = unsafe { System.realloc(p, l, size) };
        if q.is_null() {
            refused(size);
        }
        q
    }
}

/// RAM (MB): (free, total) for physical memory, then for committable
/// memory (physical + page file).
#[cfg(windows)]
pub fn ram_mb() -> Option<[u64; 4]> {
    use windows::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut m = MEMORYSTATUSEX { dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    unsafe { GlobalMemoryStatusEx(&mut m) }.ok()?;
    let mb = |v: u64| v >> 20;
    Some([mb(m.ullAvailPhys), mb(m.ullTotalPhys), mb(m.ullAvailPageFile), mb(m.ullTotalPageFile)])
}

/// RAM margin (MB) below which Gear Comp frees layers: 1/12 of the machine, at
/// least 4 GB (8 GB out of 96). `GEAR_COMP_TEST_RAM_MARGIN_MB` forces it (tests).
pub fn margin_mb(total: u64) -> u64 {
    std::env::var("GEAR_COMP_TEST_RAM_MARGIN_MB").ok().and_then(|v| v.parse().ok()).unwrap_or((total / 12).max(4096))
}

#[cfg(not(windows))]
pub fn ram_mb() -> Option<[u64; 4]> {
    // no commit limit as on Windows (overcommit): physical memory plus swap stands for it
    let m = adam_core::platform::memory()?;
    let mb = |v: u64| v >> 20;
    Some([mb(m.available), mb(m.total), mb(m.available + m.swap_free), mb(m.total + m.swap_total)])
}

/// A refused request: report only once (what follows stops Gear Comp). A small refused
/// request leaves little chance for the report itself; we try anyway. A request refused inside
/// a deliberate probe (`adam_core::alloc_probe::fallible`: is there room for this file?) is an
/// answer the caller handles, not a report.
fn refused(size: usize) {
    if adam_core::alloc_probe::probing() || REPORTED.swap(true, Ordering::SeqCst) {
        return;
    }
    let ram = ram_mb().map(|[a, t, ca, ct]| format!("free RAM {a} MB of {t} MB; free commit {ca} MB of {ct} MB")).unwrap_or_default();
    let bt = std::backtrace::Backtrace::force_capture();
    let mo = size as f64 / (1024.0 * 1024.0);
    let text = format!("Gear Comp {}\nOUT OF RAM: request of {size} bytes ({mo:.1} MB) refused\n{ram}\n\n{bt}\n", env!("CARGO_PKG_VERSION"));
    let dir = adam_core::platform::data_dir();
    let _ = std::fs::create_dir_all(&dir);
    let file = dir.join("crash.txt");
    let _ = std::fs::write(&file, &text);
    adam_core::session_log::try_line("crash", &format!("out of RAM: request of {mo:.1} MB refused; {ram}\nreport: {}", file.display()));
    note!("{text}");
    // a window opened behind the others (--background): the report only, no dialog in front of them
    if crate::background::behind() {
        return;
    }
    let _ = rfd::MessageDialog::new()
        .set_level(rfd::MessageLevel::Error)
        .set_title("Gear Comp")
        // (the memory figures stay in the crash file and the log: they mean little to most users)
        .set_description(crate::i18n::fill(
            crate::i18n::t("Gear Comp stops: the computer's memory (RAM) is full (it needed {} MB more).\n\nClose other software, or open fewer images at a time.\nDetails: {}{}"),
            &[
                &format!("{mo:.0}"),
                &file.display(),
                &crate::backup::last_written().map(|b| crate::i18n::fill(crate::i18n::t("\n\nBackup (less than a minute old), offered at the next start:\n{}"), &[&b.display()])).unwrap_or_default(),
            ],
        ))
        .show();
}
