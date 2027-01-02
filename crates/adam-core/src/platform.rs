//! What differs between Windows, Linux and macOS: where settings, data and caches live, machine
//! memory and disk space, and handing a file or folder to the system (file manager, browser).
//!
//! | | Windows | Linux | macOS |
//! |---|---|---|---|
//! | `config_dir` (settings, layouts) | `%APPDATA%\GearComp` | `$XDG_CONFIG_HOME/gear-comp` (`~/.config/gear-comp`) | `~/Library/Application Support/GearComp` |
//! | `data_dir` (backups, logs, live link) | `%LOCALAPPDATA%\GearComp` | `$XDG_DATA_HOME/gear-comp` (`~/.local/share/gear-comp`) | `~/Library/Application Support/GearComp` |
//! | `cache_root` (tiles, sequences, USD, AI results) | `%LOCALAPPDATA%\GearComp\cache` | `$XDG_CACHE_HOME/gear-comp` (`~/.cache/gear-comp`) | `~/Library/Caches/GearComp` |
//!
//! When the variables they come from are missing, the folders fall back to the system's
//! temporary folder, so callers always get a path.
//!
//! `GEAR_COMP_HOME` (set by `gear-comp --home <dir>`) puts all three in one folder for that run alone:
//! `<dir>/config`, `<dir>/data` and `<dir>/cache`, on every system. Nothing of the user's own
//! settings, data or caches is then read or written.
//!
//! Secrets (the live link for external agents, the assistant's API key) stay with the user's
//! account on Linux and macOS: `make_private_dir` (the data folder, 0700, at launch and from its
//! creation), `write_private` (a file 0600 from its creation), and `data_dir_is_temp` (the
//! temporary fallback, shared by every account: no secret is read or written there). Windows is
//! unchanged (`%LOCALAPPDATA%` is the user's own). Knows nothing of which files are secret: the
//! callers (adam-view's `cli_assistant`, `assistant`, `run`) choose.

use std::path::{Path, PathBuf};

fn home() -> Option<PathBuf> {
    std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).filter(|h| !h.is_empty()).map(PathBuf::from)
}

/// The isolated session's folder (`GEAR_COMP_HOME`, set by `gear-comp --home`), if any.
pub fn session_home() -> Option<PathBuf> {
    std::env::var_os("GEAR_COMP_HOME").filter(|h| !h.is_empty()).map(PathBuf::from)
}

/// The settings, data and cache folders of an isolated session in `home`.
pub fn home_layout(home: &Path) -> [PathBuf; 3] {
    [home.join("config"), home.join("data"), home.join("cache")]
}

/// `$VAR` if set and absolute, else `~/<rest>` (XDG base directories).
#[cfg_attr(any(windows, target_os = "macos"), allow(dead_code))]
fn xdg(var: &str, rest: &str) -> Option<PathBuf> {
    std::env::var_os(var).map(PathBuf::from).filter(|p| p.is_absolute()).or_else(|| home().map(|h| h.join(rest)))
}

/// Folder of the user's settings (preferences, layouts, workspaces).
pub fn config_dir() -> PathBuf {
    if let Some(h) = session_home() {
        let [config, _, _] = home_layout(&h);
        return config;
    }
    #[cfg(windows)]
    let d = std::env::var_os("APPDATA").map(|d| PathBuf::from(d).join("GearComp"));
    #[cfg(target_os = "macos")]
    let d = home().map(|h| h.join("Library/Application Support/GearComp"));
    #[cfg(not(any(windows, target_os = "macos")))]
    let d = xdg("XDG_CONFIG_HOME", ".config").map(|d| d.join("gear-comp"));
    d.unwrap_or_else(|| std::env::temp_dir().join("GearComp"))
}

/// Folder of the machine's own data: backups, crash reports, logs, the live link file for
/// external agents, assistant settings.
pub fn data_dir() -> PathBuf {
    if let Some(h) = session_home() {
        let [_, data, _] = home_layout(&h);
        return data;
    }
    #[cfg(windows)]
    let d = std::env::var_os("LOCALAPPDATA").map(|d| PathBuf::from(d).join("GearComp"));
    #[cfg(target_os = "macos")]
    let d = home().map(|h| h.join("Library/Application Support/GearComp"));
    #[cfg(not(any(windows, target_os = "macos")))]
    let d = xdg("XDG_DATA_HOME", ".local/share").map(|d| d.join("gear-comp"));
    d.unwrap_or_else(|| std::env::temp_dir().join("GearComp"))
}

/// Default root of the disk caches when neither the settings nor `GEAR_COMP_CACHE` give one: a folder
/// of the user's own, which every account can write (not the root of C:).
pub fn cache_root() -> PathBuf {
    if let Some(h) = session_home() {
        let [_, _, cache] = home_layout(&h);
        return cache;
    }
    #[cfg(windows)]
    let d = std::env::var_os("LOCALAPPDATA").map(|d| PathBuf::from(d).join("GearComp").join("cache"));
    #[cfg(target_os = "macos")]
    let d = home().map(|h| h.join("Library/Caches/GearComp"));
    #[cfg(not(any(windows, target_os = "macos")))]
    let d = xdg("XDG_CACHE_HOME", ".cache").map(|d| d.join("gear-comp"));
    d.unwrap_or_else(|| std::env::temp_dir().join("gear-comp-cache"))
}

/// Extension of a dynamic library on this system, without the dot (format plugins).
pub fn library_extension() -> &'static str {
    if cfg!(windows) {
        "dll"
    } else if cfg!(target_os = "macos") {
        "dylib"
    } else {
        "so"
    }
}

/// File name of the dynamic library a crate named `name` builds to (`my_plugin` →
/// `my_plugin.dll`, `libmy_plugin.so`, `libmy_plugin.dylib`).
pub fn library_file_name(name: &str) -> String {
    if cfg!(windows) {
        format!("{name}.dll")
    } else {
        format!("lib{name}.{}", library_extension())
    }
}

/// Whether files can be created in `dir` (made if missing): a probe file is written, then removed.
pub fn dir_writable(dir: &Path) -> bool {
    if std::fs::create_dir_all(dir).is_err() {
        return false;
    }
    let probe = dir.join(format!(".adam-write-test-{}", std::process::id()));
    let ok = std::fs::write(&probe, b"").is_ok();
    let _ = std::fs::remove_file(&probe);
    ok
}

/// The disk cache folder in use: `GEAR_COMP_CACHE` (set from the settings) or `cache_root()`.
pub fn cache_dir() -> PathBuf {
    std::env::var_os("GEAR_COMP_CACHE").filter(|v| !v.is_empty()).map(PathBuf::from).unwrap_or_else(cache_root)
}

/// Whether `data_dir()` is the temporary-folder fallback (no home folder): a folder every account
/// of the machine can reach, where nothing secret is read or written. Always false on Windows.
pub fn data_dir_is_temp() -> bool {
    !cfg!(windows) && data_dir() == std::env::temp_dir().join("GearComp")
}

/// Makes `dir` private to the user's account: 0700 on Linux and macOS, created with those rights
/// when missing (never made then restricted; its parents keep the default rights), brought to
/// 0700 when it exists. Nothing on Windows.
pub fn make_private_dir(dir: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
        // a file in the way is an error from the creation (it is not a folder, so it is not "brought to 0700")
        if !dir.is_dir() {
            if let Some(parent) = dir.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::DirBuilder::new().mode(0o700).create(dir)?;
        }
        // the umask only narrows the rights above; an existing folder, or a narrower umask, ends at exactly 0700
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))?;
    }
    let _ = dir;
    Ok(())
}

/// Writes `contents` to `path`, readable and writable by the user's account only: 0600 on Linux
/// and macOS from its creation (never created then restricted), an existing file rewritten and
/// brought to 0600; its folder made by `make_private_dir`. `std::fs::write` on Windows.
pub fn write_private(path: &Path, contents: &[u8]) -> std::io::Result<()> {
    let folder = path.parent().filter(|p| !p.as_os_str().is_empty());
    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        if let Some(folder) = folder {
            make_private_dir(folder)?;
        }
        let mut f = std::fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(path)?;
        // an existing file keeps its old rights at open: narrowed before the new contents go in
        f.set_permissions(std::fs::Permissions::from_mode(0o600))?;
        f.write_all(contents)
    }
    #[cfg(not(unix))]
    {
        if let Some(folder) = folder {
            std::fs::create_dir_all(folder)?;
        }
        std::fs::write(path, contents)
    }
}

/// Key under which a file path is compared: paths are case-insensitive on Windows only, so two
/// files that differ by case stay two files on Linux and macOS.
pub fn path_key(p: &str) -> String {
    let p = p.replace('\\', "/");
    if cfg!(windows) {
        p.to_lowercase()
    } else {
        p
    }
}

/// Physical memory of the machine, in bytes.
pub fn total_ram() -> Option<u64> {
    #[cfg(windows)]
    {
        let m = win::memory_status()?;
        Some(m.total_phys)
    }
    #[cfg(target_os = "linux")]
    {
        meminfo("MemTotal:")
    }
    #[cfg(target_os = "macos")]
    {
        let mut v: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        let name = c"hw.memsize";
        let r = unsafe { libc::sysctlbyname(name.as_ptr(), &mut v as *mut u64 as *mut _, &mut len, std::ptr::null_mut(), 0) };
        (r == 0 && v > 0).then_some(v)
    }
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    None
}

/// Memory figures of the machine, in bytes.
#[derive(Clone, Copy, Debug)]
pub struct Memory {
    pub total: u64,
    /// what new allocations can get without swapping
    pub available: u64,
    /// swap (Linux) or page file beyond physical memory (Windows)
    pub swap_total: u64,
    pub swap_free: u64,
}

/// Bytes available for an optional allocation without swapping. On Windows,
/// a machine with free physical pages can still be out of commit space.
pub fn allocation_headroom() -> Option<u64> {
    #[cfg(windows)]
    {
        let m = win::memory_status()?;
        Some(m.avail_phys.min(m.avail_page))
    }
    #[cfg(not(windows))]
    {
        memory().map(|m| m.available)
    }
}

/// Physical memory and swap, for reports and for freeing caches before the machine runs out.
pub fn memory() -> Option<Memory> {
    #[cfg(windows)]
    {
        let m = win::memory_status()?;
        // the commit limit counts physical memory plus the page file
        Some(Memory {
            total: m.total_phys,
            available: m.avail_phys,
            swap_total: m.total_page.saturating_sub(m.total_phys),
            swap_free: m.avail_page.saturating_sub(m.avail_phys),
        })
    }
    #[cfg(target_os = "linux")]
    {
        Some(Memory {
            total: meminfo("MemTotal:")?,
            available: meminfo("MemAvailable:")?,
            swap_total: meminfo("SwapTotal:").unwrap_or(0),
            swap_free: meminfo("SwapFree:").unwrap_or(0),
        })
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    None
}

#[cfg(target_os = "linux")]
fn meminfo(key: &str) -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = s.lines().find(|l| l.starts_with(key))?;
    let kb: u64 = line[key.len()..].trim().trim_end_matches("kB").trim().parse().ok()?;
    Some(kb * 1024)
}

/// Free space for the user on the disk holding `dir` (or its nearest existing parent), in bytes.
pub fn free_disk(dir: &Path) -> Option<u64> {
    let mut d = dir;
    while !d.exists() {
        d = d.parent()?;
    }
    #[cfg(windows)]
    {
        win::free_disk(d)
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let c = std::ffi::CString::new(d.as_os_str().as_bytes()).ok()?;
        let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
        (unsafe { libc::statvfs(c.as_ptr(), &mut s) } == 0).then(|| s.f_bavail as u64 * s.f_frsize as u64)
    }
    #[cfg(not(any(windows, unix)))]
    None
}

/// Lowers the calling thread's scheduling priority (background reading, cache filling), so it
/// does not compete with the interface.
pub fn lower_thread_priority() {
    #[cfg(windows)]
    win::lower_thread_priority();
    #[cfg(target_os = "linux")]
    unsafe {
        // per-thread on Linux: the thread id is the "process" of setpriority
        let tid = libc::syscall(libc::SYS_gettid) as libc::id_t;
        libc::setpriority(libc::PRIO_PROCESS, tid, 10);
    }
    #[cfg(target_os = "macos")]
    unsafe {
        libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_UTILITY, 0);
    }
}

/// This machine's name, as the network knows it: what a file written on a share carries to say
/// which machine holds it. Never empty.
pub fn host_name() -> String {
    #[cfg(unix)]
    {
        let mut buf = [0u8; 256];
        if unsafe { libc::gethostname(buf.as_mut_ptr() as *mut libc::c_char, buf.len()) } == 0 {
            let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
            let s = String::from_utf8_lossy(&buf[..end]).trim().to_string();
            if !s.is_empty() {
                return s;
            }
        }
    }
    std::env::var("COMPUTERNAME")
        .or_else(|_| std::env::var("HOSTNAME"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "this-machine".into())
}

/// Whether the process `pid` still runs (another user's counts as running). Tells the files of a
/// program that crashed from those of one still open; a number no process can have is not running.
pub fn process_alive(pid: u32) -> bool {
    if pid == 0 || pid > i32::MAX as u32 {
        return false;
    }
    if pid == std::process::id() {
        return true;
    }
    #[cfg(windows)]
    {
        win::process_alive(pid)
    }
    #[cfg(unix)]
    {
        // signal 0 sends nothing and only checks; refused (EPERM) means it runs under another user
        let r = unsafe { libc::kill(pid as libc::pid_t, 0) };
        r == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
    }
    #[cfg(not(any(windows, unix)))]
    false
}

/// A number that says when the process `pid` was created: the same number later means the same
/// process, another one means the number was given to another process since. Only compared for
/// equality (the unit differs from one system). None when it cannot be known.
pub fn process_start_stamp(pid: u32) -> Option<u64> {
    #[cfg(windows)]
    {
        win::process_start_stamp(pid)
    }
    #[cfg(target_os = "linux")]
    {
        // /proc/<pid>/stat: field 22, the start in ticks since boot; the name (field 2) may hold spaces
        let s = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        let after = &s[s.rfind(')')? + 1..];
        after.split_whitespace().nth(19)?.parse().ok()
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        // lstart is written in the locale and time zone of the caller: fixed, so that a Gear Comp
        // started from a terminal and one started from the Finder read the same text
        let o = std::process::Command::new("ps")
            .args(["-o", "lstart=", "-p", &pid.to_string()])
            .env("LC_ALL", "C")
            .env("TZ", "UTC")
            .output()
            .ok()?;
        let t = String::from_utf8_lossy(&o.stdout).trim().to_string();
        if !o.status.success() || t.is_empty() {
            return None;
        }
        // FNV-1a: the same text gives the same number in every build (DefaultHasher does not promise it)
        Some(t.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3)))
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = pid;
        None
    }
}

/// A program Gear Comp starts without a console window of its own: Windows opens one for every
/// console program a windowed program runs (the farm renderer, Python, a command-line tool);
/// nothing to do on the other systems.
pub fn no_console(cmd: &mut std::process::Command) -> &mut std::process::Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    cmd
}

/// Does a folder's metadata say that nothing can be written into it? Windows' read-only
/// attribute on a folder says nothing about writing into it, so only the other systems answer.
pub fn dir_readonly(meta: &std::fs::Metadata) -> bool {
    !cfg!(windows) && meta.permissions().readonly()
}

/// `from` renamed to `to`, over the file that is there, tolerating another program that holds
/// one of the two for a moment: Windows refuses the rename while an antivirus looks at the file
/// just written, or while a reader has the old one open. Tried for about a second.
pub fn rename_replacing(from: &Path, to: &Path) -> std::io::Result<()> {
    // (32: Windows' sharing violation, which has no `ErrorKind` of its own)
    let held = |e: &std::io::Error| e.kind() == std::io::ErrorKind::PermissionDenied || (cfg!(windows) && e.raw_os_error() == Some(32));
    let mut tries = 0;
    loop {
        match std::fs::rename(from, to) {
            Err(e) if held(&e) && tries < 40 => {
                tries += 1;
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
            r => return r,
        }
    }
}

/// `from` renamed to `to` in the same folder, never over a file that is there (`AlreadyExists`),
/// tolerating another program that holds `from` for a moment as [`rename_replacing`] does.
///
/// On Windows it is one rename. A hard link whose first name is then deleted would do as much, but
/// about one file in fifty published that way could not be replaced later: once it had been written
/// again, Windows refused every rename over it (access denied) for more than 15 seconds.
#[cfg(windows)]
pub fn rename_new(from: &Path, to: &Path) -> std::io::Result<()> {
    let mut tries = 0;
    loop {
        match win::rename_new(from, to) {
            Err(e) if (e.kind() == std::io::ErrorKind::PermissionDenied || e.raw_os_error() == Some(32)) && tries < 40 => {
                tries += 1;
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
            r => return r,
        }
    }
}

/// `from` renamed to `to` in the same folder, never over a file that is there (`AlreadyExists`).
#[cfg(not(windows))]
pub fn rename_new(from: &Path, to: &Path) -> std::io::Result<()> {
    match std::fs::hard_link(from, to) {
        // (published: a first name that cannot be deleted is no failure)
        Ok(()) => {
            let _ = std::fs::remove_file(from);
            Ok(())
        }
        Err(_) => reserve_then_rename(from, to),
    }
}

/// [`rename_new`] on volumes without hard links: the name is reserved by an empty file, which one
/// rename replaces. Another program sees the reservation as a file already there.
#[cfg(not(windows))]
fn reserve_then_rename(from: &Path, to: &Path) -> std::io::Result<()> {
    drop(std::fs::File::create_new(to)?);
    std::fs::rename(from, to).inspect_err(|_| {
        if std::fs::metadata(to).is_ok_and(|m| m.is_file() && m.len() == 0) {
            let _ = std::fs::remove_file(to);
        }
    })
}

/// Opens a file or folder with the system's default application (a folder in the file manager,
/// an HTML page in the browser). Returns false when nothing could be started.
pub fn open_path(path: &Path) -> bool {
    #[cfg(windows)]
    let mut c = {
        let mut c = std::process::Command::new("explorer");
        c.arg(path);
        c
    };
    #[cfg(target_os = "macos")]
    let mut c = {
        let mut c = std::process::Command::new("open");
        c.arg(path);
        c
    };
    #[cfg(not(any(windows, target_os = "macos")))]
    let mut c = {
        let mut c = std::process::Command::new("xdg-open");
        c.arg(path);
        c
    };
    no_console(&mut c).spawn().is_ok()
}

/// Opens a web page in the system's default browser. Not `open_path`: on Windows the file
/// manager takes an address with a query (`?a=b`) for a folder and opens itself instead.
pub fn open_url(url: &str) -> bool {
    if !url.starts_with("https://") && !url.starts_with("http://") {
        return false;
    }
    #[cfg(windows)]
    let mut c = {
        // the URL protocol handler: the default browser, the address passed whole
        let mut c = std::process::Command::new("rundll32.exe");
        c.arg("url.dll,FileProtocolHandler").arg(url);
        c
    };
    #[cfg(target_os = "macos")]
    let mut c = {
        let mut c = std::process::Command::new("open");
        c.arg(url);
        c
    };
    #[cfg(not(any(windows, target_os = "macos")))]
    let mut c = {
        let mut c = std::process::Command::new("xdg-open");
        c.arg(url);
        c
    };
    no_console(&mut c).spawn().is_ok()
}

/// Shows a file selected in the file manager, or opens the folder when the system cannot select.
/// For a path that does not exist, opens its nearest existing parent folder.
pub fn reveal_path(path: &Path) -> bool {
    let mut p = path.to_path_buf();
    while !p.exists() {
        match p.parent() {
            Some(q) if !q.as_os_str().is_empty() => p = q.to_path_buf(),
            _ => return false,
        }
    }
    if p.is_file() {
        #[cfg(windows)]
        {
            let mut arg = std::ffi::OsString::from("/select,");
            arg.push(&p);
            return no_console(std::process::Command::new("explorer").arg(arg)).spawn().is_ok();
        }
        #[cfg(target_os = "macos")]
        {
            return std::process::Command::new("open").arg("-R").arg(&p).spawn().is_ok();
        }
        #[cfg(not(any(windows, target_os = "macos")))]
        {
            // no portable "select" on Linux desktops: open the folder
            if let Some(parent) = p.parent() {
                return open_path(parent);
            }
        }
    }
    open_path(&p)
}

/// Folders holding the system's and the user's fonts.
pub fn font_dirs() -> Vec<PathBuf> {
    let mut v = Vec::new();
    #[cfg(windows)]
    {
        v.push(PathBuf::from(std::env::var("WINDIR").unwrap_or_else(|_| "C:/Windows".into())).join("Fonts"));
        if let Some(l) = std::env::var_os("LOCALAPPDATA") {
            v.push(PathBuf::from(l).join("Microsoft/Windows/Fonts"));
        }
    }
    #[cfg(target_os = "macos")]
    {
        v.extend(["/System/Library/Fonts", "/System/Library/Fonts/Supplemental", "/Library/Fonts"].map(PathBuf::from));
        v.extend(home().map(|h| h.join("Library/Fonts")));
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        v.extend(xdg("XDG_DATA_HOME", ".local/share").map(|d| d.join("fonts")));
        v.extend(home().map(|h| h.join(".fonts")));
        v.extend(["/usr/share/fonts", "/usr/local/share/fonts"].map(PathBuf::from));
    }
    v
}

/// First of `names` (file names such as `segoeui.ttf` or `DejaVuSans.ttf`, compared without
/// case) found in the font folders or their sub-folders (Linux sorts fonts by family).
pub fn find_font(names: &[&str]) -> Option<PathBuf> {
    use std::collections::HashMap;
    use std::sync::OnceLock;
    static INDEX: OnceLock<HashMap<String, PathBuf>> = OnceLock::new();
    let index = INDEX.get_or_init(|| {
        let mut m = HashMap::new();
        let mut stack: Vec<(PathBuf, u32)> = font_dirs().into_iter().map(|d| (d, 0)).collect();
        while let Some((d, depth)) = stack.pop() {
            for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
                let p = e.path();
                if p.is_dir() {
                    if depth < 4 {
                        stack.push((p, depth + 1));
                    }
                } else if let Some(n) = p.file_name() {
                    m.entry(n.to_string_lossy().to_lowercase()).or_insert(p);
                }
            }
        }
        m
    });
    names.iter().find_map(|n| index.get(&n.to_lowercase()).cloned())
}

#[cfg(windows)]
mod win {
    #[repr(C)]
    pub struct MemStatus {
        pub len: u32,
        pub load: u32,
        pub total_phys: u64,
        pub avail_phys: u64,
        pub total_page: u64,
        pub avail_page: u64,
        pub total_virt: u64,
        pub avail_virt: u64,
        pub avail_ext: u64,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(b: *mut MemStatus) -> i32;
        fn GetDiskFreeSpaceExW(dir: *const u16, avail: *mut u64, total: *mut u64, free: *mut u64) -> i32;
        fn GetCurrentThread() -> isize;
        fn SetThreadPriority(h: isize, p: i32) -> i32;
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> isize;
        fn GetExitCodeProcess(h: isize, code: *mut u32) -> i32;
        fn CloseHandle(h: isize) -> i32;
        fn GetLastError() -> u32;
        fn GetProcessTimes(h: isize, created: *mut u64, exited: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
        fn MoveFileExW(from: *const u16, to: *const u16, flags: u32) -> i32;
    }

    /// A path as Windows' own functions take it, longer than 260 characters included (`\\?\`).
    fn long_path(p: &std::path::Path) -> std::io::Result<Vec<u16>> {
        use std::os::windows::ffi::OsStrExt;
        let p: Vec<u16> = std::path::absolute(p)?.as_os_str().encode_wide().collect();
        let wide = |s: &str| s.encode_utf16().collect::<Vec<u16>>();
        let (start, rest) = match &p[..] {
            _ if p.len() < 240 || p.starts_with(&wide(r"\\?\")) || p.starts_with(&wide(r"\\.\")) => (Vec::new(), &p[..]),
            [a, b, rest @ ..] if [*a, *b] == [b'\\' as u16; 2] => (wide(r"\\?\UNC\"), rest),
            _ => (wide(r"\\?\"), &p[..]),
        };
        Ok(start.into_iter().chain(rest.iter().copied()).chain([0]).collect())
    }

    /// One rename, refused when `to` is there.
    pub fn rename_new(from: &std::path::Path, to: &std::path::Path) -> std::io::Result<()> {
        let (from, to) = (long_path(from)?, long_path(to)?);
        if unsafe { MoveFileExW(from.as_ptr(), to.as_ptr(), 0) } == 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(())
    }

    /// The creation time (FILETIME: 100 ns since 1601) of a process.
    pub fn process_start_stamp(pid: u32) -> Option<u64> {
        const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
        let h = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if h == 0 {
            return None;
        }
        let (mut c, mut e, mut k, mut u) = (0u64, 0u64, 0u64, 0u64);
        let ok = unsafe { GetProcessTimes(h, &mut c, &mut e, &mut k, &mut u) } != 0;
        unsafe { CloseHandle(h) };
        ok.then_some(c)
    }

    pub fn process_alive(pid: u32) -> bool {
        const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
        const STILL_ACTIVE: u32 = 259;
        const ERROR_ACCESS_DENIED: u32 = 5;
        let h = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if h == 0 {
            // there, but another user's: not ours to open
            return unsafe { GetLastError() } == ERROR_ACCESS_DENIED;
        }
        let mut code = 0u32;
        let known = unsafe { GetExitCodeProcess(h, &mut code) } != 0;
        unsafe { CloseHandle(h) };
        known && code == STILL_ACTIVE
    }

    pub fn memory_status() -> Option<MemStatus> {
        let mut m: MemStatus = unsafe { std::mem::zeroed() };
        m.len = std::mem::size_of::<MemStatus>() as u32;
        (unsafe { GlobalMemoryStatusEx(&mut m) } != 0).then_some(m)
    }

    pub fn free_disk(dir: &std::path::Path) -> Option<u64> {
        use std::os::windows::ffi::OsStrExt;
        let w: Vec<u16> = dir.as_os_str().encode_wide().chain([0]).collect();
        let (mut a, mut t, mut f) = (0u64, 0u64, 0u64);
        (unsafe { GetDiskFreeSpaceExW(w.as_ptr(), &mut a, &mut t, &mut f) } != 0).then_some(a)
    }

    pub fn lower_thread_priority() {
        // THREAD_PRIORITY_BELOW_NORMAL
        unsafe { SetThreadPriority(GetCurrentThread(), -1) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folders_are_absolute_and_named_for_the_program() {
        for d in [config_dir(), data_dir(), cache_root()] {
            assert!(d.is_absolute(), "{d:?}");
            let name = if cfg!(any(windows, target_os = "macos")) { "GearComp" } else { "gear-comp" };
            assert!(d.components().any(|c| c.as_os_str() == name), "{d:?}");
        }
    }

    #[test]
    fn caches_in_a_folder_of_the_user() {
        #[cfg(windows)]
        assert!(cache_root().starts_with(data_dir()), "{:?}", cache_root());
        let d = std::env::temp_dir().join(format!("adam_writable_{}", std::process::id()));
        assert!(dir_writable(&d.join("cache")));
        // a folder that cannot be made (a file is in the way)
        std::fs::write(d.join("file"), b"").unwrap();
        assert!(!dir_writable(&d.join("file").join("cache")));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A new file takes its name, never one that is taken, and a failure leaves nothing behind;
    /// what was published is replaced afterwards like any file (on Windows some were not when
    /// published by a hard link: see `rename_new`).
    #[test]
    fn a_new_name_is_never_taken_from_another_file() {
        let d = fresh_dir("rename_new");
        // (longer than the 260 characters of Windows' older functions)
        let long = d.join("a".repeat(120)).join("b".repeat(120)).join("c".repeat(60));
        std::fs::create_dir_all(&long).unwrap();
        for dir in [&d, &long] {
            let (new, out) = (dir.join("new.part"), dir.join("new.wav"));
            assert!(rename_new(&new, &out).is_err(), "nothing to rename");
            assert!(!out.exists());
            for round in 0..100 {
                std::fs::write(&new, vec![7u8; 12_000]).unwrap();
                rename_new(&new, &out).unwrap_or_else(|e| panic!("round {round}: {e}"));
                assert!(!new.exists() && std::fs::read(&out).unwrap().len() == 12_000);
                std::fs::write(&out, b"other").unwrap();
                std::fs::write(&new, b"finished").unwrap();
                assert_eq!(rename_new(&new, &out).unwrap_err().kind(), std::io::ErrorKind::AlreadyExists);
                assert_eq!((std::fs::read(&out).unwrap(), std::fs::read(&new).unwrap()), (b"other".to_vec(), b"finished".to_vec()));
                rename_replacing(&new, &out).unwrap_or_else(|e| panic!("round {round}, replaced: {e}"));
                assert_eq!(std::fs::read(&out).unwrap(), b"finished");
                std::fs::remove_file(&out).unwrap();
            }
        }
        #[cfg(not(windows))]
        {
            let (new, out) = (d.join("new.part"), d.join("new.wav"));
            assert!(reserve_then_rename(&new, &out).is_err());
            assert!(!out.exists(), "the reservation goes with the failure");
            std::fs::write(&new, b"finished").unwrap();
            reserve_then_rename(&new, &out).unwrap();
            assert_eq!(std::fs::read(&out).unwrap(), b"finished");
            std::fs::write(&new, b"later").unwrap();
            assert_eq!(reserve_then_rename(&new, &out).unwrap_err().kind(), std::io::ErrorKind::AlreadyExists);
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The new file, then the old one, held as an antivirus or a reader does (no deletion
    /// shared): a plain rename is refused, `rename_replacing` waits for the file to be let go.
    #[cfg(windows)]
    #[test]
    fn a_file_held_for_a_moment_is_still_replaced() {
        use std::os::windows::fs::OpenOptionsExt;
        let d = fresh_dir("held");
        let (new, old) = (d.join("new.tmp"), d.join("old.txt"));
        for held in [&new, &old] {
            std::fs::write(&new, b"new").unwrap();
            std::fs::write(&old, b"old").unwrap();
            let hold = std::fs::OpenOptions::new().read(true).share_mode(1 | 2).open(held).unwrap();
            assert!(std::fs::rename(&new, &old).is_err(), "{held:?} was not held");
            let holder = std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(150));
                drop(hold);
            });
            rename_replacing(&new, &old).unwrap();
            holder.join().unwrap();
            assert_eq!(std::fs::read(&old).unwrap(), b"new");
            assert!(!new.exists());
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    /// An empty folder of its own for one test.
    fn fresh_dir(test: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("adam_platform_{test}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[cfg(unix)]
    fn mode(p: &Path) -> u32 {
        use std::os::unix::fs::PermissionsExt;
        std::fs::metadata(p).unwrap().permissions().mode() & 0o777
    }

    #[cfg(unix)]
    fn set_mode(p: &Path, m: u32) {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(p, std::fs::Permissions::from_mode(m)).unwrap();
    }

    #[test]
    fn write_private_writes_the_contents() {
        let dir = fresh_dir("wp_new");
        let f = dir.join("live.json");
        write_private(&f, b"secret").unwrap();
        assert_eq!(std::fs::read(&f).unwrap(), b"secret");
        #[cfg(unix)]
        assert_eq!(mode(&f), 0o600);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_private_replaces_an_existing_file_whole() {
        let dir = fresh_dir("wp_existing");
        let f = dir.join("assistant.json");
        std::fs::write(&f, b"a much longer previous content").unwrap();
        #[cfg(unix)]
        set_mode(&f, 0o644);
        write_private(&f, b"new").unwrap();
        assert_eq!(std::fs::read(&f).unwrap(), b"new");
        #[cfg(unix)]
        assert_eq!(mode(&f), 0o600);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_private_makes_the_missing_folder() {
        let dir = fresh_dir("wp_folder");
        let d = dir.join("adam");
        write_private(&d.join("live.json"), b"x").unwrap();
        assert!(d.join("live.json").is_file());
        #[cfg(unix)]
        assert_eq!(mode(&d), 0o700);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn write_private_fails_when_the_path_is_a_folder() {
        let d = fresh_dir("wp_is_dir");
        assert!(write_private(&d, b"x").is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[cfg(unix)]
    #[test]
    fn make_private_dir_makes_a_missing_folder_and_keeps_the_default_rights_of_its_parents() {
        let root = fresh_dir("mpd_missing");
        let d = root.join("parent").join("adam");
        make_private_dir(&d).unwrap();
        assert_eq!(mode(&d), 0o700);
        // the parent made on the way is not restricted: its rights are the default ones (0777 less the umask)
        assert_ne!(mode(&root.join("parent")) & 0o500, 0, "{:o}", mode(&root.join("parent")));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn make_private_dir_closes_an_existing_folder_and_keeps_its_contents() {
        let d = fresh_dir("mpd_existing");
        set_mode(&d, 0o755);
        std::fs::write(d.join("f"), b"kept").unwrap();
        make_private_dir(&d).unwrap();
        assert_eq!(mode(&d), 0o700);
        assert_eq!(std::fs::read(d.join("f")).unwrap(), b"kept");
        // twice is the same
        make_private_dir(&d).unwrap();
        assert_eq!(mode(&d), 0o700);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[cfg(unix)]
    #[test]
    fn make_private_dir_fails_when_a_file_is_in_the_way() {
        let dir = fresh_dir("mpd_file");
        let f = dir.join("file");
        std::fs::write(&f, b"").unwrap();
        assert!(make_private_dir(&f).is_err());
        assert!(make_private_dir(&f.join("sub")).is_err());
        assert_eq!(std::fs::read(&f).unwrap(), b"");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_isolated_session_keeps_its_three_folders_apart_inside_its_home() {
        let home = Path::new("sessions").join("making-of");
        let [config, data, cache] = home_layout(&home);
        for d in [&config, &data, &cache] {
            assert!(d.starts_with(&home), "{d:?}");
        }
        assert!(config != data && data != cache && config != cache);
        // the data folder is never the temporary fallback there: secrets may be kept in it
        assert!(!data.starts_with(std::env::temp_dir()));
    }

    #[test]
    fn data_dir_is_not_temp_with_a_home_folder() {
        assert!(home().is_some(), "the tests need a home folder");
        assert!(!data_dir_is_temp());
    }

    #[test]
    fn path_keys_fold_case_on_windows_only() {
        assert_eq!(path_key("a\\B/c.EXR"), if cfg!(windows) { "a/b/c.exr" } else { "a/B/c.EXR" });
    }

    #[test]
    fn machine_figures() {
        let ram = total_ram().expect("total RAM");
        assert!(ram > 256 << 20, "{ram}");
        if let Some(m) = memory() {
            assert!(m.available <= m.total && m.total == ram, "{m:?}");
        }
        let free = free_disk(&std::env::temp_dir().join("does/not/exist")).expect("free disk");
        assert!(free > 0);
    }

    /// Our own process runs; numbers no process can have do not.
    #[test]
    fn process_liveness() {
        assert!(process_alive(std::process::id()));
        assert!(!process_alive(0));
        assert!(!process_alive(u32::MAX - 3));
        assert!(!process_alive(i32::MAX as u32 - 3));
    }
}
