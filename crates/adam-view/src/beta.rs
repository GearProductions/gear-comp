//! Reports (Help > Send a report…) and, at startup, a notice when a newer release is published.
//!
//! No sign-in, no token (`beta/open.rs`). The releases are read from the public API, and the
//! program posts nothing: it prepares the report, shows what it holds, and the user copies it,
//! saves the log to read it first, or opens the project's new-issue page with the text filled
//! in (never the log).
//!
//! This file holds what the flow says of this computer. Every network call runs in a thread;
//! the interface only reads the results from a channel and never waits.

use serde_json::Value;
use std::time::Duration;

mod open;
pub use crate::update::is_newer;
pub use open::Beta;

/// The project's repository on GitHub, `owner/name`: its releases are the update notice, its
/// issues the reports. A build names another one (a fork) with the
/// environment variable `GEAR_COMP_REPO` at compile time; set to nothing, the build has no
/// update check and no issue page.
const REPO: &str = match option_env!("GEAR_COMP_REPO") {
    Some(r) => r,
    None => "GearProductions/gear-comp",
};
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
/// Lines of today's session log saved for the user.
const LOG_LINES: usize = 200;
/// Crash report joined to a report: its head (message and top of the call stack) is what helps.
const CRASH_CHARS: usize = 15_000;
const TITLE_CHARS: usize = 70;

// ---------------------------------------------------------------------------------------------
// Pure parts (unit-tested, no network)

/// The `message` of a GitHub API error, or the start of the body.
fn api_message(body: &str) -> String {
    serde_json::from_str::<Value>(body).ok().and_then(|v| v["message"].as_str().map(str::to_string)).unwrap_or_else(|| short(body))
}

fn short(s: &str) -> String {
    let s = s.trim();
    match s.char_indices().nth(200) {
        Some((i, _)) => format!("{}…", &s[..i]),
        None => s.to_string(),
    }
}

/// A value in a cell of the facts table.
fn cell(s: &str) -> String {
    s.replace('|', "\\|").replace(['\n', '\r'], " ")
}

// ---------------------------------------------------------------------------------------------
// Network (threads only)

fn agent() -> ureq::Agent {
    ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(30))).http_status_as_error(false).build().into()
}

fn user_agent() -> String {
    format!("GearComp/{VERSION}")
}

// ---------------------------------------------------------------------------------------------
// What a report says of this computer

/// System and version, e.g. `Windows 11 24H2 (build 26200.6899) x86_64`.
fn os_version() -> String {
    #[cfg(windows)]
    let os = {
        use windows::core::w;
        use windows::Win32::System::Registry::{RegGetValueW, HKEY_LOCAL_MACHINE, RRF_RT_REG_DWORD, RRF_RT_REG_SZ};
        let key = w!("SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion");
        let text = |name: windows::core::PCWSTR| -> String {
            let mut buf = [0u16; 128];
            let mut size = (buf.len() * 2) as u32;
            let r = unsafe { RegGetValueW(HKEY_LOCAL_MACHINE, key, name, RRF_RT_REG_SZ, None, Some(buf.as_mut_ptr() as *mut _), Some(&mut size)) };
            if r.is_err() {
                return String::new();
            }
            String::from_utf16_lossy(&buf[..(size as usize / 2).saturating_sub(1)])
        };
        let build = text(w!("CurrentBuildNumber"));
        let display = text(w!("DisplayVersion"));
        let mut ubr = 0u32;
        let mut size = 4u32;
        let _ = unsafe { RegGetValueW(HKEY_LOCAL_MACHINE, key, w!("UBR"), RRF_RT_REG_DWORD, None, Some(&mut ubr as *mut u32 as *mut _), Some(&mut size)) };
        // the registry's product name still says Windows 10 on Windows 11: the build tells
        let name = if build.parse::<u32>().unwrap_or(0) >= 22000 { "Windows 11" } else { "Windows 10" };
        format!("{name} {display} (build {build}.{ubr})")
    };
    #[cfg(target_os = "linux")]
    let os = std::fs::read_to_string("/etc/os-release")
        .ok()
        .and_then(|s| s.lines().find_map(|l| l.strip_prefix("PRETTY_NAME=").map(|v| v.trim_matches('"').to_string())))
        .unwrap_or_else(|| "Linux".into());
    #[cfg(not(any(windows, target_os = "linux")))]
    let os = std::env::consts::OS.to_string();
    format!("{os} {}", std::env::consts::ARCH)
}

/// The end of today's session log.
fn log_tail() -> String {
    let file = adam_core::session_log::log_dir().join(format!("adam-{}.log", adam_core::session_log::local_now().date()));
    let Ok(bytes) = std::fs::read(&file) else { return String::new() };
    let text = String::from_utf8_lossy(&bytes);
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(LOG_LINES)..].join("\n")
}

/// The crash report, when it is less than a day old.
fn recent_crash() -> Option<String> {
    let file = adam_core::platform::data_dir().join("crash.txt");
    let age = std::fs::metadata(&file).ok()?.modified().ok()?.elapsed().ok()?;
    if age > Duration::from_secs(24 * 3600) {
        return None;
    }
    std::fs::read(&file).ok().map(|b| String::from_utf8_lossy(&b).into_owned())
}

/// Opens an https page in the system's browser (the window's own link handling is not built in).
pub(crate) fn open_url(url: &str) -> bool {
    url.starts_with("https://") && adam_core::platform::open_url(url)
}

// ---------------------------------------------------------------------------------------------
// Interface

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn api_errors() {
        assert_eq!(api_message(r#"{"message":"Not Found"}"#), "Not Found");
        assert_eq!(api_message(" plain text "), "plain text");
    }
}
